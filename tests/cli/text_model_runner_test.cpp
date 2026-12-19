#include "src/cli/serve/text_model_runner.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <semaphore>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/cli/serve/component_text_cache.hpp"
#include "src/cli/serve/continuation_disk_store.hpp"
#include "src/core/json.hpp"
#include "src/models/qwen/control_tokens.hpp"
#include "src/models/qwen/vision/prompt.hpp"
#include "tests/cache/fake_adapter.hpp"

using superroc::tokenization::kImEnd;
using superroc::tokenization::kImStart;

namespace {

namespace cc = superroc::cache;
namespace ct = superroc::cache::testing;

using superroc::server::ChatRequest;
using superroc::server::ComponentCacheResources;
using superroc::server::ComponentCaptureBuffer;
using superroc::server::TextDecodeSelection;
using superroc::server::TextExecutionPlan;
using superroc::server::TextExecutionPlanKind;
using superroc::server::TextModelRunner;
using superroc::server::TextPrefillStep;
using superroc::server::TextPromptContext;
using superroc::server::TextRunnerAdvance;
using superroc::server::TextRunnerCapabilities;
using superroc::server::TextRunnerDescriptor;
using superroc::server::TextRunnerDiskCacheOptions;
using superroc::server::TextRunnerMeasuredResources;
using superroc::server::TextRunnerPool;
using superroc::server::TextRunnerResourceClaim;
using superroc::server::TextRunnerSnapshot;
using superroc::server::TextRunnerState;
using superroc::server::TextRunnerToken;

// Serialized size the persistent fixtures below write: four 64-bit words.
// A single constant names it so the staging budget in the disk-only test is
// computed from the same payload the runner stores.
constexpr std::size_t kPersistentSnapshotPayloadBytes =
    4 * sizeof(std::uint64_t);

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}

struct FakeStats {
  bool fail_after_advance{false};
  std::size_t states_created{0};
  std::size_t invalidations{0};
  std::size_t snapshot_restores{0};
  std::size_t snapshot_size_queries{0};
  std::size_t snapshot_captures{0};
  std::size_t cancellation_bindings{0};
  std::size_t cancellation_clears{0};
  std::vector<std::vector<TextRunnerToken>> prepared_prefixes;
  std::vector<std::size_t> prefill_spans;
  std::vector<TextRunnerToken> advanced_tokens;
  std::vector<std::vector<TextRunnerToken>> advanced_batches;
};

class FakeState final : public TextRunnerState {
public:
  FakeState(std::shared_ptr<FakeStats> stats, std::size_t measured_bytes)
      : stats_(std::move(stats)), measured_bytes_(measured_bytes) {}

  void SetCancellationCheck(const CancellationCheck& is_cancelled) override {
    cancellation_armed = static_cast<bool>(is_cancelled);
    if (is_cancelled) {
      ++stats_->cancellation_bindings;
    } else {
      ++stats_->cancellation_clears;
    }
  }

  bool cancellation_armed{false};

  void Invalidate() noexcept override {
    ++stats_->invalidations;
    position = 0;
    decode_count = 0;
    frontier.reset();
  }

  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {
        .per_request_state_bytes = measured_bytes_,
        .temporary_scratch_bytes = 16,
    };
  }

  std::size_t position{0};
  std::size_t decode_count{0};
  std::optional<TextRunnerToken> frontier;

private:
  std::shared_ptr<FakeStats> stats_;
  std::size_t measured_bytes_;
};

FakeState& RequireFakeState(TextRunnerState& state) {
  auto* fake = dynamic_cast<FakeState*>(&state);
  if (fake == nullptr) {
    throw std::logic_error("unexpected fake runner state");
  }
  return *fake;
}

const FakeState& RequireFakeState(const TextRunnerState& state) {
  const auto* fake = dynamic_cast<const FakeState*>(&state);
  if (fake == nullptr) {
    throw std::logic_error("unexpected fake runner state");
  }
  return *fake;
}

class FakeRunner : public TextModelRunner {
public:
  FakeRunner(std::shared_ptr<FakeStats> stats, std::size_t measured_bytes = 64,
             std::size_t state_capacity_bytes = 256,
             std::size_t retained_snapshot_capacity_bytes = 256)
      : stats_(std::move(stats)),
        measured_bytes_(measured_bytes),
        state_capacity_bytes_(state_capacity_bytes),
        retained_snapshot_capacity_bytes_(retained_snapshot_capacity_bytes) {}

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = "fake-model",
        .state_abi = "fake-state-v1",
        .max_context = 64,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
            },
        .persistence = std::nullopt,
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    return {
        .resident_weights_bytes = std::nullopt,
        .state_capacity_bytes = state_capacity_bytes_,
        .per_request_state_bytes = 64,
        .temporary_scratch_bytes = 16,
        .retained_snapshot_capacity_bytes = retained_snapshot_capacity_bytes_,
        .retained_snapshot_ceiling_bytes = retained_snapshot_ceiling_bytes,
        .requires_device_runtime_lock = false,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {
        {
            .kind = TextExecutionPlanKind::kSerial,
            .physical_width = 1,
        },
        {
            .kind = TextExecutionPlanKind::kBatched,
            .physical_width = 2,
        },
        {
            .kind = TextExecutionPlanKind::kBatched,
            .physical_width = 4,
        },
    };
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    std::vector<TextRunnerToken> tokens;
    tokens.reserve(text.size());
    for (const char value : text) {
      tokens.push_back(static_cast<unsigned char>(value));
    }
    return tokens;
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    if (request.messages.empty()) {
      return std::nullopt;
    }
    return Tokenize(request.messages.front().content);
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::string text;
    for (const TextRunnerToken token : tokens) {
      text += std::to_string(token);
    }
    return text;
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    ++stats_->states_created;
    return std::make_unique<FakeState>(stats_, measured_bytes_);
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    const auto& fake = RequireFakeState(state);
    if (fake.position != prefix.size()) {
      throw std::logic_error("fake retained prefix position mismatch");
    }
    stats_->prepared_prefixes.emplace_back(prefix.begin(), prefix.end());
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& fake = RequireFakeState(state);
    if (offset != fake.position || offset >= prompt.size()) {
      throw std::logic_error("invalid fake prefill position");
    }
    const std::size_t consumed =
        std::min(max_input_tokens, prompt.size() - offset);
    stats_->prefill_spans.push_back(consumed);
    fake.position += consumed;
    const bool ready = fake.position == prompt.size();
    if (ready) {
      fake.frontier = 90;
    }
    return {
        .consumed_tokens = consumed,
        .decode_ready = ready,
    };
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state,
      superroc::sampling::SamplerState&) const override {
    auto& fake = RequireFakeState(state);
    if (!fake.frontier.has_value()) {
      throw std::logic_error("fake state has no decode frontier");
    }
    if (fake.decode_count == 2) {
      return {
          .stop = true,
          .token = 0,
          .piece = {},
      };
    }
    const TextRunnerToken token =
        *fake.frontier + static_cast<TextRunnerToken>(fake.decode_count);
    return {
        .token = token,
        .piece = std::to_string(token),
    };
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& fake = RequireFakeState(state);
    stats_->advanced_tokens.push_back(token);
    ++fake.position;
    ++fake.decode_count;
    if (stats_->fail_after_advance)
      throw std::runtime_error("injected failure after state mutation");
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    std::vector<TextRunnerToken> tokens;
    tokens.reserve(advances.size());
    for (const auto& advance : advances) {
      tokens.push_back(advance.token);
    }
    stats_->advanced_batches.push_back(std::move(tokens));
    for (const auto& advance : advances) {
      Advance(advance.state.get(), advance.token);
    }
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireFakeState(state).position;
  }

protected:
  std::shared_ptr<FakeStats> stats_;
  std::size_t measured_bytes_;
  std::size_t state_capacity_bytes_;
  std::size_t retained_snapshot_capacity_bytes_;

public:
  std::optional<std::size_t> retained_snapshot_ceiling_bytes;

private:
};

// /v1/completions and /completion tokenize RAW prompts through
// TokenizeRawPrompt: the GGUF BOS goes in front exactly once, token arrays
// and chat renders are never touched. FakeRunner's Tokenize maps text bytes
// one to one, so a BOS of 'H' (72) reads as a prompt that starts with the
// BOS text.
void TestRawPromptBosRule() {
  class BosRunner final : public FakeRunner {
  public:
    using FakeRunner::FakeRunner;
    std::optional<TextRunnerToken> raw_bos;
    [[nodiscard]] std::optional<TextRunnerToken> RawPromptBos() const override {
      return raw_bos;
    }
  };

  const auto stats = std::make_shared<FakeStats>();
  const TextRunnerToken kFakeBos = static_cast<TextRunnerToken>('H');

  // Flag false: the encoding reaches the executor unchanged.
  BosRunner plain(stats);
  Expect(plain.RawPromptBos() == std::nullopt,
         "a runner without a raw-prompt BOS reports none");
  Expect(
      plain.TokenizeRawPrompt("Hi") == std::vector<TextRunnerToken>{'H', 'i'},
      "no GGUF BOS leaves the raw prompt untouched");
  Expect(plain.TokenizeRawPrompt("") == std::vector<TextRunnerToken>{},
         "no GGUF BOS leaves an empty raw prompt empty");

  // Flag true: one BOS in front, and the prompt_tokens count carries it.
  BosRunner bos(stats);
  bos.raw_bos = kFakeBos;
  Expect(bos.TokenizeRawPrompt("i") == std::vector<TextRunnerToken>{'H', 'i'},
         "the GGUF BOS is prepended to the raw prompt");
  Expect(bos.TokenizeRawPrompt("") == std::vector<TextRunnerToken>{kFakeBos},
         "an empty raw prompt becomes just the BOS");
  Expect(bos.TokenizeRawPrompt("Hi") == std::vector<TextRunnerToken>{'H', 'i'},
         "a prompt that starts with the BOS text gets exactly one BOS");
  Expect(bos.TokenizeRawPrompt("H") == std::vector<TextRunnerToken>{'H'},
         "a bare BOS text prompt is not doubled");

  // Tokenize() itself stays flag-blind: control text and chat renders go
  // through it and must not grow a BOS.
  Expect(bos.Tokenize("i") == std::vector<TextRunnerToken>{'i'},
         "Tokenize ignores the raw-prompt BOS");
}

void TestPromptCountingValidatesCapabilitiesBeforeInference() {
  const auto stats = std::make_shared<FakeStats>();
  FakeRunner runner(stats);
  ChatRequest request;
  Expect(!runner.CountPromptTokens(request),
         "unsupported template has no count");
  superroc::tokenization::ChatMessage message;
  message.role = superroc::tokenization::ChatRole::kUser;
  message.content = std::string(runner.Descriptor().max_context + 1, 'x');
  request.messages.push_back(message);
  Expect(runner.CountPromptTokens(request) == message.content.size(),
         "counting accepts text beyond the execution context");
  // A text renderer can ignore images. Counting must reject them first,
  // including images carried by a tool result.
  for (const auto role : {superroc::tokenization::ChatRole::kUser,
                          superroc::tokenization::ChatRole::kTool}) {
    auto& input = request.messages.front();
    input.role = role;
    input.images = {{0, std::make_shared<const std::vector<std::uint8_t>>(
                            std::initializer_list<std::uint8_t>{1})}};
    bool rejected = false;
    try {
      (void)runner.CountPromptTokens(request);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Expect(rejected,
           "text-only counting rejects images instead of dropping them");
  }
  Expect(stats->states_created == 0 && stats->prefill_spans.empty() &&
             stats->advanced_tokens.empty(),
         "counting never creates execution state or runs inference");
}

void TestBoundedPrefillDecodeAndPrefixReuse() {
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<FakeRunner>(stats);
  TextRunnerPool pool(runner, 1);

  Expect(pool.runner().Descriptor().model_id == "fake-model",
         "pool exposes the validated runner");
  Expect(pool.capacity() == 1, "pool exposes its bounded capacity");

  {
    auto request = pool.Acquire({1, 2, 3, 4});
    Expect(static_cast<bool>(request), "cold request acquires state");
    Expect(!request.cache_hit(), "first request is a miss");
    Expect(request.cached_prompt_tokens() == 0,
           "cold request starts at token zero");

    const auto first = request.Prefill(2);
    Expect(first.consumed_tokens == 2 && !first.decode_ready,
           "first prefill obeys its input budget");
    const auto second = request.Prefill(8);
    Expect(second.consumed_tokens == 2 && second.decode_ready,
           "second prefill reaches the decode frontier");

    const auto token_0 = request.SelectNext();
    Expect(!token_0.stop && token_0.token == 90,
           "first frontier token is selected");
    request.Advance();
    const auto token_1 = request.SelectNext();
    Expect(!token_1.stop && token_1.token == 91,
           "second frontier token is selected");
    request.Advance();
    Expect(request.SelectNext().stop,
           "runner reports an explicit stop boundary");
    request.Commit();
  }

  {
    auto extension = pool.Acquire({1, 2, 3, 4, 90, 91, 7, 8});
    Expect(extension.cache_hit(), "exact extension reuses opaque state");
    Expect(extension.cached_prompt_tokens() == 6,
           "cache boundary includes advanced decode tokens");
    Expect(
        stats->prepared_prefixes ==
            std::vector<std::vector<TextRunnerToken>>({{1, 2, 3, 4, 90, 91}}),
        "runner prepares retained metadata before suffix prefill");
    const auto suffix = extension.Prefill(16);
    Expect(suffix.consumed_tokens == 2 && suffix.decode_ready,
           "only the uncached suffix is prefetched");
    extension.Invalidate();
  }

  Expect(stats->prefill_spans == std::vector<std::size_t>({2, 2, 2}),
         "runner receives deterministic bounded prefill work units");
  Expect(stats->advanced_tokens == std::vector<TextRunnerToken>({90, 91}),
         "runner receives one decode advance per emitted token");
}

void TestAbandonedRequestRollsBackState() {
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<FakeRunner>(stats);
  TextRunnerPool pool(runner, 1);

  {
    auto request = pool.Acquire({4, 5, 6});
    (void)request.Prefill(3);
  }
  Expect(stats->invalidations == 1,
         "abandoned request invalidates partially executed state");

  auto retry = pool.Acquire({4, 5, 6, 7});
  Expect(!retry.cache_hit(), "rolled-back state is not reusable");
  retry.Invalidate();
}

void TestRequestBindsAndClearsCancellation() {
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<FakeRunner>(stats);
  TextRunnerPool pool(runner, 1);

  auto request = pool.Acquire({4, 5, 6}, [] { return false; });
  Expect(stats->cancellation_bindings == 1,
         "request binds its cancellation check to opaque state");
  request.Invalidate();
  Expect(stats->cancellation_clears == 1,
         "request clears its cancellation check before releasing state");
}

void TestBatchedAdvancePreservesIndependentRequests() {
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<FakeRunner>(stats);
  TextRunnerPool pool(runner, 2);

  auto first = pool.Acquire({1});
  auto second = pool.Acquire({2});
  Expect(first.Prefill(1).decode_ready && second.Prefill(1).decode_ready,
         "independent requests reach their decode frontiers");
  Expect(first.SelectNext().token == 90 && second.SelectNext().token == 90,
         "independent requests select their pending tokens");

  const auto plan = pool.SelectDecodePlan(2);
  Expect(
      plan.kind == TextExecutionPlanKind::kBatched && plan.physical_width == 2,
      "two ready requests select W=2");

  std::array<TextRunnerPool::Request*, 2> requests{&first, &second};
  pool.AdvanceBatch(requests, plan);
  Expect(stats->advanced_batches ==
             std::vector<std::vector<TextRunnerToken>>{{90, 90}},
         "one batched runner call receives both request tokens");

  Expect(first.SelectNext().token == 91 && second.SelectNext().token == 91,
         "batched advance independently updates both request states");
  first.Invalidate();
  second.Invalidate();
}

void TestResourceClaimsAreValidatedBeforeAllocation() {
  auto stats = std::make_shared<FakeStats>();
  bool rejected = false;
  try {
    auto runner = std::make_shared<FakeRunner>(stats, 64, 159);
    TextRunnerPool pool(runner, 2);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Expect(rejected, "aggregate request-state claim must fit capacity");
  Expect(stats->states_created == 0,
         "invalid resource claim is rejected before state allocation");
}

class FakeSnapshot final : public TextRunnerSnapshot {
public:
  FakeSnapshot(std::size_t position, std::size_t decode_count,
               std::optional<TextRunnerToken> frontier)
      : position(position), decode_count(decode_count), frontier(frontier) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return sizeof(FakeSnapshot);
  }

  std::size_t position;
  std::size_t decode_count;
  std::optional<TextRunnerToken> frontier;
};

class SnapshotRunner : public FakeRunner {
public:
  using FakeRunner::FakeRunner;

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    auto descriptor = FakeRunner::Descriptor();
    descriptor.capabilities.snapshot = true;
    descriptor.capabilities.fork = true;
    return descriptor;
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState&) const override {
    ++stats_->snapshot_size_queries;
    return sizeof(FakeSnapshot);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    ++stats_->snapshot_captures;
    const auto& fake = RequireFakeState(state);
    return std::make_unique<FakeSnapshot>(fake.position, fake.decode_count,
                                          fake.frontier);
  }

  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override {
    const auto* fake = dynamic_cast<const FakeSnapshot*>(&snapshot);
    if (fake == nullptr) {
      throw std::invalid_argument("snapshot type mismatch");
    }
    auto& restored = RequireFakeState(state);
    restored.position = fake->position;
    restored.decode_count = fake->decode_count;
    restored.frontier = fake->frontier;
    ++stats_->snapshot_restores;
  }
};

class PartialRetentionRunner final : public SnapshotRunner {
public:
  using SnapshotRunner::SnapshotRunner;
  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    auto descriptor = SnapshotRunner::Descriptor();
    descriptor.capabilities.partial_prefill_retention = true;
    return descriptor;
  }
  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    armed_during_prefill.push_back(RequireFakeState(state).cancellation_armed);
    return SnapshotRunner::Prefill(state, prompt, offset, max_input_tokens);
  }
  mutable std::vector<bool> armed_during_prefill;
};

class InPassRunner final : public SnapshotRunner {
public:
  using SnapshotRunner::SnapshotRunner;
  bool fail_after_prefill{false};
  mutable std::size_t through_calls{0};
  TextRunnerDescriptor Descriptor() const override {
    auto descriptor = SnapshotRunner::Descriptor();
    descriptor.capabilities.in_pass_checkpoint = true;
    return descriptor;
  }
  std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState&, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::size_t boundary) const override {
    if (boundary <= offset ||
        boundary >= std::min(prompt.size(), offset + budget))
      return std::nullopt;
    return sizeof(FakeSnapshot);
  }
  TextPrefillStep PrefillThrough(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget, std::size_t boundary,
      std::unique_ptr<TextRunnerSnapshot>* checkpoint,
      const std::function<std::unique_ptr<TextRunnerSnapshot>()>&)
      const override {
    ++through_calls;
    if (checkpoint != nullptr) {
      ++stats_->snapshot_captures;
      *checkpoint = std::make_unique<FakeSnapshot>(boundary, 0, 90);
    }
    auto step = FakeRunner::Prefill(state, prompt, offset, budget);
    if (fail_after_prefill) {
      auto& fake = RequireFakeState(state);
      fake.decode_count = 7;
      fake.frontier = 777;
      throw std::runtime_error("injected in-pass failure after state mutation");
    }
    step.checkpoint_ms = 2;
    return step;
  }
};

void TestInPassStableCheckpoint() {
  auto stats = std::make_shared<FakeStats>();
  TextRunnerPool pool(std::make_shared<InPassRunner>(stats), 1);
  auto first = pool.Acquire({1, 2, 3, 40, 41}, {}, {}, {}, true, 3);
  const auto step = first.Prefill(64);
  Expect(step.consumed_tokens == 5 && step.decode_ready,
         "in-pass checkpoint completes framing in the same forward");
  Expect(stats->snapshot_captures == 1 &&
             stats->prefill_spans == std::vector<std::size_t>{5},
         "one prefill captures the stable boundary before mutation");
  const auto commit = first.Commit();
  Expect(commit.snapshot_ms >= 2,
         "in-pass capture contributes to snapshot phase timing");
  auto second = pool.Acquire({1, 2, 3, 50, 51, 7, 40, 41}, {}, {}, {}, true, 6);
  Expect(second.cached_prompt_tokens() == 3,
         "rewritten framing restores the in-pass boundary");
  Expect(second.Prefill(64).decode_ready,
         "warm rewritten turn captures its next boundary in one pass");
  second.Commit();
  auto third = pool.Acquire({1, 2, 3, 50, 51, 7, 60, 61}, {}, {}, {}, true, 6);
  Expect(third.cached_prompt_tokens() == 6,
         "the stable checkpoint advances on warm turns");
  third.Invalidate();
}

// A refused reservation drops the in-pass copy, never the pass shape: the
// prompt runs as the same one pass a kept capture uses, and the drop is
// counted.
void TestInPassRefusalKeepsThePassShape() {
  const std::vector<TextRunnerToken> prompt{1, 2, 3, 40, 41};
  auto kept_stats = std::make_shared<FakeStats>();
  auto kept_runner = std::make_shared<InPassRunner>(kept_stats);
  TextRunnerPool kept(kept_runner, 1);
  auto first = kept.Acquire(prompt, {}, {}, {}, true, 3);
  (void)first.Prefill(64);
  const auto kept_commit = first.Commit();
  auto refused_stats = std::make_shared<FakeStats>();
  auto refused_runner = std::make_shared<InPassRunner>(
      refused_stats, 64, 256, sizeof(FakeSnapshot) - 1);
  TextRunnerPool refused(refused_runner, 1);
  auto second = refused.Acquire(prompt, {}, {}, {}, true, 3);
  const auto step = second.Prefill(64);
  const auto refused_commit = second.Commit();
  Expect(kept_stats->prefill_spans == std::vector<std::size_t>{5} &&
             refused_stats->prefill_spans == kept_stats->prefill_spans &&
             step.consumed_tokens == 5 && step.decode_ready,
         "a refused stable reservation runs the kept capture's one pass");
  Expect(kept_runner->through_calls == 1 && refused_runner->through_calls == 1,
         "both passes run through the stable boundary");
  Expect(kept_commit.dropped_in_pass_captures == 0 &&
             refused_commit.dropped_in_pass_captures == 1 &&
             refused_stats->snapshot_captures == 0,
         "the refused copy is dropped, counted and never taken");
}

struct ComponentFakeState final : TextRunnerState {
  ct::FakeAdapter& adapter;
  cc::Slot& slot;
  ComponentFakeState(ct::FakeAdapter& adapter, cc::Slot& slot)
      : adapter(adapter), slot(slot) {}
  void Invalidate() noexcept override { (void)adapter.Invalidate(slot); }
};

/// Component-cache fake for the dual in-pass plumbing: one pass, the runner
/// leases captured ascending by boundary.
class ComponentInPassRunner final : public TextModelRunner {
public:
  mutable ct::FakeAdapter* adapter{};
  bool refuse_pair{false};
  bool refuse_boundary{false};
  bool in_pass_grid{false};
  /// Rows the fake cannot freeze: off this alignment, or past this count.
  std::size_t grid_alignment{128};
  std::size_t grid_limit{4};
  std::size_t pass_rows{16384};
  /// Two-row blocks in the fake's pool: 4096 rows unless a test needs more.
  std::size_t row_blocks{2048};
  mutable std::size_t prefill_calls{0};
  struct GridPass {
    std::size_t first, last;
    std::vector<std::size_t> views;
    std::size_t late, stable;
  };
  mutable std::vector<GridPass> grid_passes;
  std::size_t canonical_min_pass_rows{0};
  bool partial_retention{false};
  mutable std::size_t pair_byte_queries{0};
  mutable std::size_t pair_through_calls{0};
  mutable std::vector<std::pair<std::size_t, std::size_t>> pair_boundaries;
  mutable std::size_t boundary_byte_queries{0};
  mutable std::size_t boundary_through_calls{0};
  mutable std::vector<std::size_t> boundary_positions;

  [[nodiscard]] bool UsesComponentCache() const override { return true; }
  std::unique_ptr<TextRunnerState> CreateState() const override {
    throw std::logic_error("legacy state must never be constructed");
  }
  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = "component-in-pass-fake",
        .state_abi = "component-in-pass-fake-v1",
        .max_context = 16384,
        .capabilities = {.incremental_prefill = true,
                         .snapshot = true,
                         .fork = true,
                         .final_token_advance_required = false,
                         .prefix_reuse = true,
                         .in_pass_checkpoint = true,
                         .in_pass_grid = in_pass_grid,
                         .partial_prefill_retention = partial_retention,
                         .canonical_min_pass_rows = canonical_min_pass_rows},
        .persistence = std::nullopt};
  }
  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    return {.resident_weights_bytes = std::nullopt,
            .state_capacity_bytes = 1ULL << 30,
            .per_request_state_bytes = 256,
            .temporary_scratch_bytes = 0,
            .retained_snapshot_capacity_bytes = 16ULL << 20,
            .retained_snapshot_ceiling_bytes = 64ULL << 20,
            .requires_device_runtime_lock = false};
  }
  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }
  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view) const override {
    return {1};
  }
  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest&) const override {
    return std::vector<TextRunnerToken>{1};
  }
  std::string Decode(std::span<const TextRunnerToken>) const override {
    return "";
  }
  void SetPromptContext(
      TextRunnerState&,
      std::shared_ptr<const TextPromptContext>) const override {}
  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cc::ResourceLedger& ledger,
                                std::size_t) const override {
    struct Block {
      cc::ResourceCharge pool;
      std::span<std::byte> data;
      std::shared_ptr<const void> owner;
    };
    const std::size_t private_blocks = 128;
    auto blocks = std::make_shared<std::vector<Block>>();
    const std::size_t rows = row_blocks;
    auto data = std::make_shared<std::vector<std::byte>>(rows * 16 +
                                                         private_blocks * 64);
    for (std::size_t i = 0; i < rows + private_blocks; ++i) {
      const auto size = i < rows ? std::size_t{16} : std::size_t{64};
      const auto offset = i < rows ? i * 16 : rows * 16 + (i - rows) * 64;
      auto reservation =
          ledger.Reserve(cc::ResourceCategory::kBackingFree, size);
      auto bytes = std::span(*data).subspan(offset, size);
      blocks->push_back({reservation.Convert(), bytes,
                         std::shared_ptr<const void>(data, bytes.data())});
    }
    auto resources = std::make_unique<ComponentCacheResources>();
    resources->adapter = std::make_unique<ct::FakeAdapter>();
    adapter = dynamic_cast<ct::FakeAdapter*>(resources->adapter.get());
    resources->owner = blocks;
    resources->stream = []() -> std::unique_ptr<cc::Stream> {
      return std::make_unique<ct::FakeStream>(true);
    };
    resources->transfer_batch_size = 4;
    // Next fit: a scan from the first block makes a large pool quadratic.
    auto cursor = std::make_shared<std::size_t>(0);
    resources->allocate = [blocks, data,
                           cursor](const cc::PayloadRequest& request) {
      for (std::size_t n = 0; n < blocks->size(); ++n) {
        const auto index = (*cursor + n) % blocks->size();
        const auto& block = (*blocks)[index];
        if ((request.category == cc::ResourceCategory::kPrivateState) !=
            (block.data.size() == 64))
          continue;
        try {
          auto reservation = std::make_shared<cc::ResourceReservation>(
              block.pool.ReserveBacking(request.category));
          if (request.category != cc::ResourceCategory::kPrivateState)
            *cursor = index + 1;
          return ComponentCaptureBuffer{
              block.data,
              [reservation, owner = block.owner] {
                return cc::Payload::Committed(reservation->Convert(), owner);
              },
              data.get(),
              [reservation, owner = block.owner, bytes = block.data, request](
                  cc::SlotLease& lease, auto source) {
                return cc::Payload::Borrowed(
                    lease.Borrow(request.component, request.first, request.end,
                                 std::move(*reservation), owner,
                                 bytes.first(request.bytes), source));
              }};
        } catch (const std::bad_alloc&) {
        }
      }
      throw cc::ResourceExhausted();
    };
    resources->staging = [](std::size_t size) {
      auto staged = std::make_shared<std::vector<std::uint8_t>>(size);
      return cc::StagingAllocation{staged, *staged};
    };
    resources->copy_observed_rows = [](auto source, auto destination,
                                       cc::Stream& stream) {
      return dynamic_cast<ct::FakeStream&>(stream).Submit(
          [source, destination] {
            std::memcpy(destination.data(), source.data(), destination.size());
            return cc::TransferResult::kSucceeded;
          });
    };
    return resources;
  }
  std::unique_ptr<TextRunnerState> BindComponentState(
      cc::Adapter& adapter, cc::Slot& slot) const override {
    return std::make_unique<ComponentFakeState>(
        dynamic_cast<ct::FakeAdapter&>(adapter), slot);
  }
  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    const auto& fake = dynamic_cast<ComponentFakeState&>(state);
    assert(fake.adapter.Positions(fake.slot).front().valid_rows == position);
  }
  TextPrefillStep Prefill(TextRunnerState& state,
                          std::span<const TextRunnerToken> prompt,
                          std::size_t offset,
                          std::size_t budget) const override {
    auto& s = dynamic_cast<ComponentFakeState&>(state);
    ++prefill_calls;
    const auto count = std::min({budget, prompt.size() - offset, pass_rows});
    s.adapter.Append(s.slot, prompt.subspan(offset, count),
                     prompt.subspan(offset, count));
    return {count, offset + count == prompt.size()};
  }
  PrefillGridClaim PrefillCheckpointGrid(
      const TextRunnerState&, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::span<const std::size_t> points) const override {
    PrefillGridClaim claim{
        .rows = std::min({budget, prompt.size() - offset, pass_rows})};
    for (const auto point : points) {
      if (claim.views == grid_limit || point <= offset ||
          point >= offset + claim.rows || (point - offset) % grid_alignment)
        break;
      ++claim.views;
    }
    return claim;
  }
  TextPrefillStep PrefillThroughGrid(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget, std::span<const std::size_t> grid,
      std::size_t late, std::size_t stable,
      const std::function<void(std::size_t)>& capture) const override {
    auto& s = dynamic_cast<ComponentFakeState&>(state);
    const auto count = std::min({budget, prompt.size() - offset, pass_rows});
    grid_passes.push_back(
        {offset, offset + count, {grid.begin(), grid.end()}, late, stable});
    auto at = offset;
    const auto run_to = [&](std::size_t row) {
      const auto span = prompt.subspan(at, row - at);
      s.adapter.Append(s.slot, span, span);
      at = row;
    };
    for (const auto row : grid) {
      run_to(row);
      capture(row);
    }
    for (const auto row : {late, stable}) {
      if (row == 0)
        continue;
      run_to(row);
      capture(row);
    }
    run_to(offset + count);
    return {count, offset + count == prompt.size()};
  }
  std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState&, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::size_t boundary) const override {
    const auto end = offset + std::min(budget, prompt.size() - offset);
    return boundary > offset && boundary < end && end - boundary <= 8
               ? std::optional<std::size_t>(1)
               : std::nullopt;
  }
  TextPrefillStep PrefillThrough(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget, std::size_t boundary,
      std::unique_ptr<TextRunnerSnapshot>* checkpoint,
      const std::function<std::unique_ptr<TextRunnerSnapshot>()>& capture)
      const override {
    auto& s = dynamic_cast<ComponentFakeState&>(state);
    const auto count = std::min(budget, prompt.size() - offset);
    const auto head = prompt.subspan(offset, boundary - offset);
    s.adapter.Append(s.slot, head, head);
    try {
      *checkpoint = capture();
    } catch (...) {
      checkpoint->reset();
    }
    const auto tail = prompt.subspan(boundary, offset + count - boundary);
    s.adapter.Append(s.slot, tail, tail);
    return {count, offset + count == prompt.size()};
  }
  std::optional<PrefillCheckpointPair> PrefillCheckpointPairBytes(
      const TextRunnerState&, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget, std::size_t boundary_first,
      std::size_t boundary) const override {
    ++pair_byte_queries;
    if (refuse_pair)
      return std::nullopt;
    const auto end = offset + std::min(budget, prompt.size() - offset);
    return boundary_first > offset + 1 && boundary_first >= offset + 64 &&
                   boundary_first + 64 <= boundary && boundary < end &&
                   end - boundary <= 8 && end - boundary_first <= 256
               ? std::optional<PrefillCheckpointPair>({16, 16})
               : std::nullopt;
  }
  TextPrefillStep PrefillThroughPair(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget, std::size_t boundary_first,
      std::size_t boundary,
      std::unique_ptr<TextRunnerSnapshot>* checkpoint_first,
      std::unique_ptr<TextRunnerSnapshot>* checkpoint,
      const std::function<std::unique_ptr<TextRunnerSnapshot>(std::size_t)>&
          capture) const override {
    ++pair_through_calls;
    pair_boundaries.push_back({boundary_first, boundary});
    auto& s = dynamic_cast<ComponentFakeState&>(state);
    const auto count = std::min(budget, prompt.size() - offset);
    auto append = [&](std::size_t first, std::size_t last) {
      const auto span = prompt.subspan(first, last - first);
      s.adapter.Append(s.slot, span, span);
    };
    append(offset, boundary_first);
    try {
      *checkpoint_first = capture(boundary_first);
    } catch (...) {
      checkpoint_first->reset();
    }
    append(boundary_first, boundary);
    try {
      *checkpoint = capture(boundary);
    } catch (...) {
      checkpoint->reset();
    }
    append(boundary, offset + count);
    return {count, offset + count == prompt.size()};
  }
  std::optional<std::size_t> PrefillCheckpointBoundaryBytes(
      const TextRunnerState&, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::size_t boundary) const override {
    ++boundary_byte_queries;
    if (refuse_boundary)
      return std::nullopt;
    const auto end = offset + std::min(budget, prompt.size() - offset);
    return boundary > offset && boundary < end && end - boundary <= 256
               ? std::optional<std::size_t>(16)
               : std::nullopt;
  }
  TextPrefillStep PrefillThroughBoundary(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget, std::size_t boundary,
      std::unique_ptr<TextRunnerSnapshot>* checkpoint,
      const std::function<std::unique_ptr<TextRunnerSnapshot>()>& capture)
      const override {
    ++boundary_through_calls;
    boundary_positions.push_back(boundary);
    auto& s = dynamic_cast<ComponentFakeState&>(state);
    const auto count = std::min(budget, prompt.size() - offset);
    auto append = [&](std::size_t first, std::size_t last) {
      const auto span = prompt.subspan(first, last - first);
      s.adapter.Append(s.slot, span, span);
    };
    append(offset, boundary);
    try {
      *checkpoint = capture();
    } catch (...) {
      checkpoint->reset();
    }
    append(boundary, offset + count);
    return {count, offset + count == prompt.size()};
  }
  TextDecodeSelection SelectNext(
      TextRunnerState& state,
      superroc::sampling::SamplerState&) const override {
    auto& s = dynamic_cast<ComponentFakeState&>(state);
    return {.token = static_cast<TextRunnerToken>(
                s.adapter.RecurrentHash(s.slot) % 100000),
            .piece = "x"};
  }
  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& s = dynamic_cast<ComponentFakeState&>(state);
    s.adapter.Append(s.slot, {&token, 1}, {&token, 1});
  }
  std::size_t CheckpointPosition(const TextRunnerState& state) const override {
    const auto& s = dynamic_cast<const ComponentFakeState&>(state);
    return s.adapter.Positions(s.slot).front().valid_rows;
  }
};

void TestColdCopiesWithFixedCuts() {
  {
    auto stats = std::make_shared<FakeStats>();
    auto runner = std::make_shared<InPassRunner>(stats);
    TextRunnerPool pool(runner, 1);
    auto req = pool.Acquire({1, 2, 3, 40, 41}, {}, {}, {}, false, 3);
    Expect(req.Prefill(64).decode_ready && runner->through_calls == 1,
           "in-pass shape changed on independent prompt");
    const auto result = req.Commit();
    Expect(!result.snapshot_bytes && !stats->snapshot_captures &&
               !result.dropped_in_pass_captures,
           "intentional cold skip retained or dropped a capture");
  }
  auto stats = std::make_shared<FakeStats>();
  TextRunnerPool pool(std::make_shared<SnapshotRunner>(stats), 1);
  for (int trial = 0; trial < 2; ++trial) {
    auto cold = pool.Acquire({1, 2, 3, 40, 41}, {}, {}, {}, false, 3);
    Expect(cold.cached_prompt_tokens() == 0, "cold prompt had a hit");
    Expect(cold.Prefill(64).consumed_tokens == 3, "changed stable cut");
    Expect(cold.Prefill(64).decode_ready, "lost final pass");
    (void)cold.SelectNext();
    cold.Advance();
    const auto metrics = cold.Commit();
    Expect(!metrics.snapshot_bytes && stats->snapshot_captures == 0,
           "private cold copy still captured");
  }
  auto warm = pool.Acquire({4, 5, 6, 40, 41}, {}, {}, {}, true, 3);
  Expect(warm.Prefill(64).consumed_tokens == 3, "warm stable cut");
  Expect(warm.Prefill(64).decode_ready, "warm suffix");
  warm.Commit();
  Expect(stats->snapshot_captures > 0, "normal capture disabled");
  auto next = pool.Acquire({4, 5, 6, 9}, {}, {}, {}, true, 3);
  Expect(next.cached_prompt_tokens() == 3, "stable fallback unavailable");
  next.Invalidate();
}

void TestIndependentColdText() {
  auto runner = std::make_shared<ComponentInPassRunner>();
  TextRunnerPool pool(runner, 1);
  const std::vector<TextRunnerToken> prompt(1024, 1);
  for (int i = 0; i != 2; ++i) {
    auto cold = pool.Acquire(prompt, {}, {}, {}, false, 1016);
    Expect(!cold.cache_hit() && cold.cached_prompt_tokens() == 0,
           "independent prompt must not reuse an earlier frontier");
    while (!cold.prefill_complete())
      (void)cold.Prefill(2048);
    const auto metrics = cold.Commit();
    Expect(!metrics.snapshot_bytes && !runner->pair_byte_queries &&
               !runner->boundary_byte_queries,
           "independent cold text must not capture planned private state");
  }
  // Different tokens force cold prefill with reuse enabled. The normal
  // late and stable checkpoints must still be published in this process.
  const std::vector<TextRunnerToken> other(1024, 2);
  auto normal = pool.Acquire(other, {}, {}, {}, true, 1016);
  while (!normal.prefill_complete())
    (void)normal.Prefill(2048);
  normal.Commit();
  Expect(runner->pair_through_calls == 1, "warm-capable path lost its pair");
  auto next = pool.Acquire(std::vector<TextRunnerToken>(1016, 2), {}, {}, {},
                           true, 1016);
  Expect(next.cached_prompt_tokens() == 1016, "lost stable cache hit");
  next.Invalidate();
}

void TestInPassPairPlumbing() {
  // Below the 2048-row grid interval so only the tail point is planned; the
  // stable boundary sits in the pass tail-8, P = (1024 - 192) rounded to 64.
  const std::vector<TextRunnerToken> prompt(1024, 1);
  const std::size_t stable = 1016;
  const std::size_t tail_point = 832;
  {
    auto runner = std::make_shared<ComponentInPassRunner>();
    TextRunnerPool pool(runner, 1);
    auto request = pool.Acquire(prompt, {}, {}, {}, true, stable);
    while (!request.prefill_complete())
      (void)request.Prefill(2048);
    if (superroc::server::SuperrocTailCaptureTokens() == 0) {
      // Default-off audit: with
      // SUPERROC_TAIL_CAPTURE unset the pair is never even queried.
      Expect(runner->pair_byte_queries == 0 && runner->pair_through_calls == 0,
             "SUPERROC_TAIL_CAPTURE unset must never query the pair");
      request.Invalidate();
      return;
    }
    Expect(runner->pair_byte_queries == 1 && runner->pair_through_calls == 1,
           "one pair query, one dual pass");
    Expect(runner->pair_boundaries.size() == 1 &&
               runner->pair_boundaries.front().first == tail_point &&
               runner->pair_boundaries.front().second == stable,
           "the dual pass froze the aligned tail point before the boundary");
    request.Commit();
    auto at_p = pool.Acquire(std::vector<TextRunnerToken>(
                                 prompt.begin(), prompt.begin() + tail_point),
                             {}, {}, {}, true, tail_point);
    Expect(at_p.cached_prompt_tokens() == tail_point,
           "the dual pass published the earlier P snapshot");
    at_p.Invalidate();
    auto at_s = pool.Acquire(
        std::vector<TextRunnerToken>(prompt.begin(), prompt.begin() + stable),
        {}, {}, {}, true, stable);
    Expect(at_s.cached_prompt_tokens() == stable,
           "the dual pass published the stable boundary");
    at_s.Invalidate();
  }
  {
    // Fallback to single on pair refusal: the claim fails, the tail split
    // point returns, and the request completes with both points captured
    // as in today's split passes.
    auto runner = std::make_shared<ComponentInPassRunner>();
    runner->refuse_pair = true;
    TextRunnerPool pool(runner, 1);
    auto request = pool.Acquire(prompt, {}, {}, {}, true, stable);
    while (!request.prefill_complete())
      (void)request.Prefill(2048);
    Expect(runner->pair_byte_queries == 1 && runner->pair_through_calls == 0,
           "a refused claim keeps the single-capture path");
    request.Commit();
    auto at_p = pool.Acquire(std::vector<TextRunnerToken>(
                                 prompt.begin(), prompt.begin() + tail_point),
                             {}, {}, {}, true, tail_point);
    Expect(at_p.cached_prompt_tokens() == tail_point,
           "the split fallback still captures the tail point");
    at_p.Invalidate();
  }
  {
    // A step budget ends the first pass 320 rows before the tail point. The
    // 512-token rule counts from the frontier the request reused (0 here),
    // so the last step still freezes P and the stable boundary in one pass
    // instead of ending a pass at P.
    auto runner = std::make_shared<ComponentInPassRunner>();
    TextRunnerPool pool(runner, 1);
    auto request = pool.Acquire(prompt, {}, {}, {}, true, stable);
    std::vector<std::size_t> rows;
    while (!request.prefill_complete())
      rows.push_back(request.Prefill(512).consumed_tokens);
    Expect(rows == std::vector<std::size_t>({512, 512}),
           "a short last step is one pass, not one pass per checkpoint");
    Expect(runner->pair_through_calls == 1 &&
               runner->pair_boundaries.size() == 1 &&
               runner->pair_boundaries.front().first == tail_point &&
               runner->pair_boundaries.front().second == stable,
           "the short last step froze the tail point and the boundary");
    request.Commit();
    auto at_p = pool.Acquire(std::vector<TextRunnerToken>(
                                 prompt.begin(), prompt.begin() + tail_point),
                             {}, {}, {}, true, tail_point);
    Expect(at_p.cached_prompt_tokens() == tail_point,
           "the short last step published the tail point");
    at_p.Invalidate();
  }
}

void TestGridCheckpointsRideInsideThePass() {
  const bool late = superroc::server::SuperrocTailCaptureTokens() != 0;
  const auto cached_at = [](TextRunnerPool& pool,
                            const std::vector<TextRunnerToken>& prompt,
                            std::size_t rows) {
    // An edit right after `rows`: only a checkpoint there can serve it.
    std::vector<TextRunnerToken> edited(prompt.begin(), prompt.begin() + rows);
    edited.push_back(77);
    auto request = pool.Acquire(edited, {}, {}, {}, true, rows);
    const auto cached = request.cached_prompt_tokens();
    request.Invalidate();
    return cached;
  };
  const std::size_t size = 13384, stable = 13379;
  std::vector<TextRunnerToken> prompt(size);
  for (std::size_t i = 0; i < size; ++i)
    prompt[i] = static_cast<TextRunnerToken>(1 + i % 50);
  std::vector<std::vector<std::size_t>> reuse;
  for (const bool in_pass : {false, true}) {
    auto runner = std::make_shared<ComponentInPassRunner>();
    runner->row_blocks = 16384;
    runner->in_pass_grid = in_pass;
    TextRunnerPool pool(runner, 1);
    auto request = pool.Acquire(prompt, {}, {}, {}, true, stable);
    std::size_t steps = 0;
    while (!request.prefill_complete()) {
      (void)request.Prefill(size);
      ++steps;
    }
    if (in_pass) {
      Expect(steps == 1 && runner->grid_passes.size() == 1 &&
                 runner->prefill_calls == 0,
             "grid points still cut a prompt that fits one pass");
      const auto& pass = runner->grid_passes.front();
      Expect(pass.first == 0 && pass.last == size && !pass.views.empty() &&
                 std::ranges::is_sorted(pass.views) &&
                 pass.views.back() < stable && pass.stable == stable &&
                 (pass.late != 0) == late,
             "the grid pass lost a view or the pair");
    } else {
      Expect(steps > 1 && runner->grid_passes.empty(),
             "a runner without the capability took grid views");
    }
    const auto metrics = request.Commit();
    Expect(metrics.dropped_in_pass_captures == 0, "a grid copy was dropped");
    auto& rows = reuse.emplace_back();
    for (const std::size_t edit :
         {2048U, 5000U, 6144U, 8192U, 12288U, 13312U, 13379U})
      rows.push_back(cached_at(pool, prompt, edit));
  }
  Expect(reuse[0] == reuse[1],
         "in-pass grid checkpoints serve other rows than cut ones");
  {
    // Two passes: the first stops at the pass limit, the second starts there
    // and still carries the rows it covers.
    auto runner = std::make_shared<ComponentInPassRunner>();
    runner->row_blocks = 16384;
    runner->in_pass_grid = true;
    runner->pass_rows = 8192;
    TextRunnerPool pool(runner, 1);
    auto request = pool.Acquire(prompt, {}, {}, {}, true, stable);
    std::size_t steps = 0;
    while (!request.prefill_complete()) {
      (void)request.Prefill(size);
      ++steps;
    }
    request.Commit();
    Expect(steps == 2 && runner->grid_passes.size() == 2 &&
               runner->grid_passes.front().last == 8192 &&
               runner->grid_passes.back().first == 8192 &&
               runner->grid_passes.back().stable == stable,
           "a pass-row limit must be the only cut of a grid prompt");
  }
  {
    // A row the runner cannot freeze stays a cut; the rows before it ride.
    auto runner = std::make_shared<ComponentInPassRunner>();
    runner->row_blocks = 16384;
    runner->in_pass_grid = true;
    runner->grid_limit = 1;
    TextRunnerPool pool(runner, 1);
    auto request = pool.Acquire(prompt, {}, {}, {}, true, stable);
    while (!request.prefill_complete())
      (void)request.Prefill(size);
    request.Commit();
    for (const auto& pass : runner->grid_passes)
      Expect(pass.views.size() == 1 && pass.views.front() > pass.first &&
                 pass.views.front() < pass.last,
             "a refused grid row was not left to its cut");
    Expect(cached_at(pool, prompt, 12288) == 12288,
           "a cut behind a grid pass lost its checkpoint");
  }
}

void TestInPassFailureRetainsOnlyCompletedCheckpoints() {
  auto stats = std::make_shared<FakeStats>();
  // Both the old fallback and the next stable boundary fit, with no spare
  // reservation. A leaked reservation would force the old fallback out.
  auto runner =
      std::make_shared<InPassRunner>(stats, 64, 256, 2 * sizeof(FakeSnapshot));
  TextRunnerPool pool(runner, 1);
  auto seed = pool.Acquire({1, 2, 3, 40, 41}, {}, {}, {}, true, 3);
  Expect(seed.Prefill(64).decode_ready, "seed reaches its decode frontier");
  seed.Cancel();  // Retain the stable checkpoint without a full-prompt copy.

  auto failed = pool.Acquire({1, 2, 3, 50, 51, 7, 40, 41}, {}, {}, {}, true, 6);
  Expect(failed.cached_prompt_tokens() == 3,
         "rewritten framing starts from the immutable fallback");
  runner->fail_after_prefill = true;
  bool saw_failure = false;
  try {
    (void)failed.Prefill(64);
  } catch (const std::runtime_error& error) {
    saw_failure = std::string_view(error.what()) ==
                  "injected in-pass failure after state mutation";
  }
  Expect(saw_failure, "in-pass prefill fails after changing the fake state");
  failed.Cancel();
  runner->fail_after_prefill = false;

  auto retry = pool.Acquire({1, 2, 3, 50, 51, 7, 40, 41}, {}, {}, {}, true, 6);
  Expect(retry.cached_prompt_tokens() == 3 &&
             retry.cache_restore_bytes() == sizeof(FakeSnapshot),
         "cancel restores the immutable fallback, not the failed frontier");
  const auto step = retry.Prefill(64);
  Expect(step.consumed_tokens == 5 && step.decode_ready,
         "retry recomputes all work from the failed in-pass operation");
  Expect(retry.SelectNext().token == 90,
         "retry does not inherit the failed operation's decode state");
  retry.Advance();
  retry.Commit();

  auto old_branch = pool.Acquire({1, 2, 3, 70, 71}, {}, {}, {}, true, 3);
  Expect(old_branch.cached_prompt_tokens() == 3 &&
             old_branch.cache_restore_bytes() == sizeof(FakeSnapshot),
         "released reservation lets the old fallback survive the healthy turn");
  old_branch.Invalidate();
  auto new_branch =
      pool.Acquire({1, 2, 3, 50, 51, 7, 60, 61}, {}, {}, {}, true, 6);
  Expect(new_branch.cached_prompt_tokens() == 6 &&
             new_branch.cache_restore_bytes() == sizeof(FakeSnapshot),
         "healthy retry also retains its newly completed stable boundary");
  new_branch.Invalidate();
}

class PersistentSnapshotRunner : public SnapshotRunner {
public:
  std::function<void()> before_serialize;
  PersistentSnapshotRunner(std::shared_ptr<FakeStats> stats,
                           std::string identity,
                           std::size_t retained_snapshot_capacity_bytes = 256,
                           std::size_t max_context = 64)
      : SnapshotRunner(std::move(stats), 64, 256,
                       retained_snapshot_capacity_bytes),
        identity_(identity.begin(), identity.end()),
        max_context_(max_context) {
    // Persistent entries are scoped to the engine build, like the
    // production runners' identities (AppendEngineBuildIdentity).
    superroc::server::AppendEngineBuildIdentity(identity_);
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    auto descriptor = SnapshotRunner::Descriptor();
    descriptor.max_context = max_context_;
    descriptor.persistence = superroc::server::TextRunnerPersistenceDescriptor{
        .compatibility_identity = identity_,
        .payload_version = 1,
    };
    return descriptor;
  }

  [[nodiscard]] std::size_t PersistentSnapshotPayloadBytes(
      const TextRunnerSnapshot& snapshot) const override {
    (void)RequireSnapshot(snapshot);
    return 4 * sizeof(std::uint64_t);
  }

  [[nodiscard]] std::size_t SerializePersistentSnapshot(
      const TextRunnerSnapshot& snapshot,
      std::span<std::uint8_t> destination) const override {
    if (before_serialize)
      before_serialize();
    const auto& saved = RequireSnapshot(snapshot);
    if (destination.size() != 4 * sizeof(std::uint64_t)) {
      throw std::invalid_argument("fake persistent payload size mismatch");
    }
    const std::array<std::uint64_t, 4> fields = {
        saved.position,
        saved.decode_count,
        saved.frontier.has_value() ? 1U : 0U,
        saved.frontier.value_or(0),
    };
    for (std::size_t field = 0; field < fields.size(); ++field) {
      for (std::size_t byte = 0; byte < sizeof(std::uint64_t); ++byte) {
        destination[field * sizeof(std::uint64_t) + byte] =
            static_cast<std::uint8_t>(fields[field] >> (byte * 8U));
      }
    }
    return destination.size();
  }

  void RestorePersistentSnapshot(
      TextRunnerState& state,
      std::span<const std::uint8_t> payload) const override {
    if (payload.size() != 4 * sizeof(std::uint64_t)) {
      throw std::invalid_argument("fake persistent payload size mismatch");
    }
    std::array<std::uint64_t, 4> fields{};
    for (std::size_t field = 0; field < fields.size(); ++field) {
      for (std::size_t byte = 0; byte < sizeof(std::uint64_t); ++byte) {
        fields[field] |= static_cast<std::uint64_t>(
                             payload[field * sizeof(std::uint64_t) + byte])
                         << (byte * 8U);
      }
    }
    auto& restored = RequireFakeState(state);
    restored.position = fields[0];
    restored.decode_count = fields[1];
    restored.frontier = fields[2] != 0
                            ? std::optional<TextRunnerToken>(
                                  static_cast<TextRunnerToken>(fields[3]))
                            : std::nullopt;
    ++stats_->snapshot_restores;
  }

private:
  static const FakeSnapshot& RequireSnapshot(
      const TextRunnerSnapshot& snapshot) {
    const auto* fake = dynamic_cast<const FakeSnapshot*>(&snapshot);
    if (fake == nullptr) {
      throw std::invalid_argument("snapshot type mismatch");
    }
    return *fake;
  }

  std::vector<std::uint8_t> identity_;
  std::size_t max_context_;
};

class TemporaryDirectory {
public:
  TemporaryDirectory() {
    std::string pattern = (std::filesystem::temp_directory_path() /
                           "superroc-runner-disk-cache-XXXXXX")
                              .string();
    const char* created = ::mkdtemp(pattern.data());
    if (created == nullptr) {
      throw std::runtime_error("failed to create runner cache directory");
    }
    path_ = created;
  }

  ~TemporaryDirectory() {
    std::error_code error;
    std::filesystem::remove_all(path_, error);
  }

  [[nodiscard]] const std::filesystem::path& path() const noexcept {
    return path_;
  }

private:
  std::filesystem::path path_;
};

void TestSnapshotForkAndUnsupportedCapabilities() {
  auto stats = std::make_shared<FakeStats>();
  SnapshotRunner runner(stats);
  auto state = runner.CreateState();
  RequireFakeState(*state).position = 7;
  RequireFakeState(*state).frontier = 90;
  auto snapshot = runner.Snapshot(*state);
  Expect(
      snapshot != nullptr && snapshot->PayloadBytes() == sizeof(FakeSnapshot),
      "snapshot reports its opaque payload bytes");
  auto fork = runner.CreateState();
  runner.RestoreOrFork(*fork, *snapshot);
  Expect(RequireFakeState(*fork).position == 7 &&
             RequireFakeState(*fork).frontier == 90,
         "fork restores the exact runner-owned boundary");

  FakeRunner unsupported(stats);
  bool snapshot_rejected = false;
  try {
    (void)unsupported.Snapshot(*state);
  } catch (const std::logic_error&) {
    snapshot_rejected = true;
  }
  Expect(snapshot_rejected, "unsupported snapshots fail explicitly");
}

void TestSnapshotCacheBranchesOnePrefixIntoIndependentStates() {
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<SnapshotRunner>(stats);
  TextRunnerPool pool(runner, 2);

  {
    auto root = pool.Acquire({1, 2, 3, 4});
    Expect(root.Prefill(4).decode_ready,
           "root prefix reaches its snapshot boundary");
    const auto commit = root.Commit();
    Expect(commit.snapshot_bytes == sizeof(FakeSnapshot) &&
               commit.snapshot_ms >= 0.0,
           "root commit reports retained full-copy snapshot cost");
  }

  auto first = pool.Acquire({1, 2, 3, 4, 5});
  auto second = pool.Acquire({1, 2, 3, 4, 6});
  Expect(first.cache_hit() && second.cache_hit(),
         "two simultaneous requests restore one retained snapshot");
  Expect(
      first.cached_prompt_tokens() == 4 && second.cached_prompt_tokens() == 4,
      "both branches report the same immutable root prefix");
  Expect(
      first.cache_restore_bytes() == 0 &&
          second.cache_restore_bytes() == sizeof(FakeSnapshot) &&
          first.cache_restore_ms() >= 0.0 && second.cache_restore_ms() >= 0.0,
      "one branch uses the live frontier and the other restores the snapshot");
  Expect(stats->snapshot_restores == 1,
         "only the simultaneous branch needs a snapshot copy");
  Expect(stats->states_created == 2,
         "snapshot branching reuses preallocated request states");
  Expect(stats->snapshot_size_queries == 1 && stats->snapshot_captures == 1,
         "root snapshot reserves its exact payload before capture");

  Expect(first.Prefill(1).decode_ready && second.Prefill(1).decode_ready,
         "each branch prefills only its divergent suffix");
  Expect(first.SelectNext().token == 90 && second.SelectNext().token == 90,
         "both restored branches retain an exact frontier");
  first.Advance();
  second.Advance();
  first.Commit();
  second.Commit();

  auto third = pool.Acquire({1, 2, 3, 4, 7});
  Expect(third.cache_hit() && third.cached_prompt_tokens() == 4,
         "branch commits preserve the shared root while capacity permits");
  third.Invalidate();
}

void TestSnapshotRetentionUsesPromptBoundary() {
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<SnapshotRunner>(stats);
  TextRunnerPool pool(runner, 1);

  {
    auto root = pool.Acquire({1, 2, 3, 4});
    Expect(root.Prefill(4).decode_ready,
           "root prompt reaches its decode frontier");
    Expect(stats->snapshot_captures == 0,
           "prefill returns before optional snapshot capture");
    Expect(root.SelectNext().token == 90,
           "root selects its prompt-boundary frontier");
    root.Advance();
    Expect(stats->snapshot_captures == 1,
           "snapshot is captured before generated tokens mutate the state");
    Expect(root.SelectNext().token == 91,
           "root advances beyond the reusable prompt boundary");
    root.Advance();
    const auto commit = root.Commit();
    Expect(commit.snapshot_bytes == sizeof(FakeSnapshot),
           "root commit publishes the held prompt snapshot");
  }

  {
    auto continuation = pool.Acquire({1, 2, 3, 4, 90, 91, 7});
    Expect(continuation.cache_hit() &&
               continuation.cached_prompt_tokens() == 6 &&
               continuation.cache_restore_bytes() == 0,
           "conversation reuses all executed assistant tokens without "
           "restoration");
    continuation.Invalidate();
  }

  {
    auto repeated = pool.Acquire({1, 2, 3, 4});
    Expect(repeated.cache_hit() && repeated.cached_prompt_tokens() == 4,
           "an identical prompt restores the prompt-boundary snapshot");
    Expect(repeated.prefill_complete(),
           "an exact snapshot hit retains its decode frontier");
    Expect(stats->snapshot_captures == 1,
           "an exact in-memory hit avoids another snapshot copy");
    Expect(repeated.SelectNext().token == 90,
           "exact reuse starts from the prompt rather than post-generation");
    repeated.Invalidate();
  }

  {
    auto extension = pool.Acquire({1, 2, 3, 4, 7, 8});
    Expect(extension.cache_hit() && extension.cached_prompt_tokens() == 4,
           "a prompt that omits generated tokens still reuses the root");
    const auto suffix = extension.Prefill(8);
    Expect(suffix.consumed_tokens == 2 && suffix.decode_ready,
           "only the extension after the stable prompt is prefetched");
    extension.CapturePromptSnapshot();
    Expect(stats->snapshot_captures == 2,
           "the extended prompt captures its own reusable boundary");
    Expect(extension.SelectNext().token == 90,
           "extended reuse preserves the rebuilt decode frontier");
    extension.Invalidate();
  }
}

void TestGeneratedFrontierForksBeforeMutation() {
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<SnapshotRunner>(stats);
  TextRunnerPool pool(runner, 2);
  {
    auto root = pool.Acquire({1, 2, 3, 4});
    root.Prefill(4);
    Expect(root.SelectNext().token == 90, "generated root token");
    root.Advance();
    root.Commit();
  }
  auto first = pool.Acquire({1, 2, 3, 4, 90, 5});
  auto second = pool.Acquire({1, 2, 3, 4, 90, 6});
  Expect(
      first.cached_prompt_tokens() == 5 && second.cached_prompt_tokens() == 5,
      "concurrent forks must reuse the generated frontier, not re-prefill "
      "its output");
  Expect(first.cache_restore_bytes() == 0 &&
             second.cache_restore_bytes() == sizeof(FakeSnapshot),
         "one live frontier is frozen for its peer");
  Expect(stats->snapshot_captures == 2 && stats->snapshot_restores == 1,
         "the generated frontier is copied once while the prompt is retained");
  auto blocked = pool.Acquire({9}, [] { return true; });
  Expect(!blocked, "publishing a snapshot must not release either live lease");
  Expect(first.Prefill(64).consumed_tokens == 1 &&
             second.Prefill(64).consumed_tokens == 1,
         "neither fork puts generated history into a prefill chunk");
  first.Invalidate();
  second.Invalidate();
  auto root_branch = pool.Acquire({1, 2, 3, 4, 7});
  Expect(root_branch.cached_prompt_tokens() == 4,
         "freezing a generated frontier preserves the original prompt branch");
}

void TestGeneratedFrontierPersistsForForks() {
  // Persist every frontier; spacing is checked below and by the disk store.
  TemporaryDirectory directory;
  const TextRunnerDiskCacheOptions disk{.directory = directory.path(),
                                        .capacity_bytes = 4096,
                                        .staging_capacity_bytes = 4096,
                                        .min_checkpoint_step_tokens = 0};
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<PersistentSnapshotRunner>(stats, "artifact-A");
  {
    TextRunnerPool pool(runner, 2, disk);
    auto root = pool.Acquire({1, 2, 3});
    root.Prefill(3);
    (void)root.SelectNext();
    root.Advance();
    root.Commit();
    auto continuation = pool.Acquire({1, 2, 3, 90, 4});
    Expect(continuation.cached_prompt_tokens() == 4,
           "the live frontier includes generated output");
    continuation.Invalidate();
  }
  TextRunnerPool restarted(runner, 1, disk);
  auto restored = restarted.Acquire({1, 2, 3, 90, 5});
  Expect(restored.cache_disk_hit() && restored.cached_prompt_tokens() == 4,
         "disk forks restore the generated checkpoint before suffix prefill");
  Expect(restored.Prefill(16).consumed_tokens == 1,
         "disk restoration does not re-prefill known generated tokens");

  // With the default step, the generated frontier one token past the prompt
  // is not written; a restart resumes from the prompt and re-prefills it.
  TemporaryDirectory spaced_directory;
  const TextRunnerDiskCacheOptions spaced{.directory = spaced_directory.path(),
                                          .capacity_bytes = 4096,
                                          .staging_capacity_bytes = 4096};
  {
    TextRunnerPool pool(runner, 2, spaced);
    auto root = pool.Acquire({1, 2, 3});
    root.Prefill(3);
    (void)root.SelectNext();
    root.Advance();
    root.Commit();
  }
  TextRunnerPool spaced_restart(runner, 1, spaced);
  auto resumed = spaced_restart.Acquire({1, 2, 3, 90, 5});
  Expect(resumed.cache_disk_hit() && resumed.cached_prompt_tokens() == 3 &&
             resumed.Prefill(16).consumed_tokens == 2,
         "spaced disk checkpoints resume from the nearest stored prefix");
}

void TestCancelledPrefillRetainsCompletedChunks() {
  for (const bool retains : {false, true}) {
    auto stats = std::make_shared<FakeStats>();
    const auto partial =
        std::make_shared<PartialRetentionRunner>(stats, 64, 256, 1);
    std::shared_ptr<TextModelRunner> runner =
        retains ? std::static_pointer_cast<TextModelRunner>(partial)
                : std::make_shared<SnapshotRunner>(stats);
    TextRunnerPool pool(runner, 1);
    auto request =
        pool.Acquire({1, 2, 3, 4, 5, 6}, {}, [] { return false; }, {}, true, 5);
    const auto bindings = stats->cancellation_bindings;
    const auto step = request.Prefill(4);
    Expect(step.consumed_tokens == 4 && !step.decode_ready,
           "the first chunk does not complete the prompt");
    if (retains) {
      Expect(partial->armed_during_prefill == std::vector<bool>{false} &&
                 stats->cancellation_bindings == bindings + 1,
             "a prefill step runs to completion and re-arms the cancellation");
    }
    request.Cancel();
    auto continuation =
        pool.Acquire({1, 2, 3, 4, 5, 6, 7}, {}, {}, {}, true, 6);
    if (retains) {
      Expect(continuation.cached_prompt_tokens() == 4 &&
                 continuation.cache_restore_bytes() == 0,
             "a prefill cancelled between chunks keeps its live prefix");
    } else {
      Expect(continuation.cached_prompt_tokens() == 0,
             "runners without the capability discard a partial prefill");
    }
    continuation.Invalidate();
  }
}

void TestCancellationRetainsOnlyCompletedWork() {
  for (const bool pending : {false, true}) {
    auto stats = std::make_shared<FakeStats>();
    TextRunnerPool pool(std::make_shared<SnapshotRunner>(stats), 1);
    auto request = pool.Acquire({1, 2});
    request.Prefill(2);
    Expect(request.SelectNext().token == 90, "first cancellation token");
    request.Advance();
    if (pending)
      Expect(request.SelectNext().token == 91, "selected but unexecuted token");
    request.Cancel();
    Expect(
        stats->advanced_tokens.size() == 1 && stats->snapshot_captures == 1,
        "cancellation neither advances a pending token nor starts a snapshot");
    auto continuation = pool.Acquire({1, 2, 90, 91, 7});
    Expect(continuation.cached_prompt_tokens() == 3 &&
               continuation.cache_restore_bytes() == 0,
           "cancelled conversation retains the exact completed live frontier");
    continuation.Invalidate();
    auto branch = pool.Acquire({1, 2, 8});
    Expect(branch.cached_prompt_tokens() == 2,
           "the original prompt remains available for branching after "
           "cancellation");
    branch.Invalidate();
  }

  auto stats = std::make_shared<FakeStats>();
  TextRunnerPool pool(std::make_shared<SnapshotRunner>(stats), 1);
  auto request = pool.Acquire({1, 2});
  request.Prefill(2);
  (void)request.SelectNext();
  stats->fail_after_advance = true;
  try {
    request.Advance();
    Expect(false, "mutating failure must throw");
  } catch (const std::runtime_error&) {
  }
  request.Cancel();
  auto continuation = pool.Acquire({1, 2, 90, 7});
  Expect(
      continuation.cached_prompt_tokens() == 2 &&
          continuation.cache_restore_bytes() > 0,
      "a failed operation restores the immutable prompt, never mutated state");
  continuation.Invalidate();
}

void TestPersistentSnapshotRestoresAcrossPools() {
  TemporaryDirectory directory;
  const TextRunnerDiskCacheOptions disk_cache{
      .directory = directory.path(),
      .capacity_bytes = 4096,
      .staging_capacity_bytes = 4096,
  };

  {
    auto writer_stats = std::make_shared<FakeStats>();
    auto writer = std::make_shared<PersistentSnapshotRunner>(
        writer_stats, "artifact-A", sizeof(FakeSnapshot) - 1);
    TextRunnerPool pool(writer, 1, disk_cache);
    auto request = pool.Acquire({1, 2, 3});
    Expect(request.Prefill(3).decode_ready,
           "writer reaches persistent checkpoint");
    const auto commit = request.Commit();
    Expect(commit.snapshot_bytes == 0 && commit.disk_queued_bytes > 0 &&
               commit.disk_enqueue_ms >= 0.0,
           "disk publication is independent of RAM snapshot admission");
  }

  auto reader_stats = std::make_shared<FakeStats>();
  auto reader =
      std::make_shared<PersistentSnapshotRunner>(reader_stats, "artifact-A");
  TextRunnerPool restarted(reader, 1, disk_cache);
  {
    auto cold = restarted.Acquire({1, 2, 3, 4, 5}, {}, {}, {}, false);
    Expect(!cold.cache_hit() && !cold.cache_disk_hit() &&
               cold.cached_prompt_tokens() == 0 &&
               reader_stats->snapshot_restores == 0,
           "cache_prompt=false bypasses disk restoration");
    cold.Invalidate();
  }
  auto extension = restarted.Acquire({1, 2, 3, 4, 5});
  Expect(extension.cache_hit() && extension.cache_disk_hit(),
         "clean pool restores compatible prefix from disk");
  Expect(extension.cached_prompt_tokens() == 3 &&
             extension.cache_restore_bytes() > 0 &&
             extension.cache_restore_ms() >= 0.0,
         "disk restore reports exact prefix and actual read metrics");
  Expect(extension.Prefill(8).consumed_tokens == 2,
         "restarted request prefills only its unmatched suffix");
  extension.Invalidate();

  auto incompatible_stats = std::make_shared<FakeStats>();
  auto incompatible = std::make_shared<PersistentSnapshotRunner>(
      incompatible_stats, "artifact-B");
  TextRunnerPool incompatible_pool(incompatible, 1, disk_cache);
  auto miss = incompatible_pool.Acquire({1, 2, 3, 4});
  Expect(!miss.cache_hit() && !miss.cache_disk_hit(),
         "changed compatibility identity is a cold miss");
  miss.Invalidate();
}

void TestPromptReuseCanBeDisabledPerRequest() {
  auto stats = std::make_shared<FakeStats>();
  TextRunnerPool pool(std::make_shared<SnapshotRunner>(stats), 1);
  {
    auto initial = pool.Acquire({1, 2});
    initial.Prefill(2);
    (void)initial.SelectNext();
    initial.Advance();
    initial.Commit();
  }
  const auto restores = stats->snapshot_restores;
  auto cold = pool.Acquire({1, 2, 90, 7}, {}, {}, {}, false);
  Expect(!cold.cache_hit() && cold.cached_prompt_tokens() == 0 &&
             stats->snapshot_restores == restores,
         "cache_prompt=false bypasses both live and immutable RAM frontiers");
  Expect(cold.Prefill(8).consumed_tokens == 4,
         "disabled reuse processes every prompt token");
  cold.Commit();
  auto retained = pool.Acquire({1, 2, 90, 7, 8});
  Expect(retained.cached_prompt_tokens() == 4,
         "a no-reuse request can populate the cache for later requests");
  retained.Invalidate();
}

void TestStableChatPrefixSurvivesInterruptedFraming() {
  TemporaryDirectory directory;
  const TextRunnerDiskCacheOptions disk_cache{.directory = directory.path(),
                                              .capacity_bytes = 8192,
                                              .staging_capacity_bytes = 4096};
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<PersistentSnapshotRunner>(stats, "artifact-A");
  {
    TextRunnerPool pool(runner, 1, disk_cache);
    // {1,2,3} is stable history; {40,41} opens assistant reasoning.
    auto initial = pool.Acquire({1, 2, 3, 40, 41}, {}, {}, {}, true, 3);
    auto step = initial.Prefill(64);
    Expect(step.consumed_tokens == 3 && !step.decode_ready,
           "prefill stops before mutable assistant framing");
    Expect(initial.Prefill(64).decode_ready,
           "assistant suffix completes prefill");
    (void)initial.SelectNext();
    initial.Advance();
    initial.Cancel();
    // Client omits the unfinished reasoning and closes the assistant turn.
    auto resumed = pool.Acquire({1, 2, 3, 50, 51, 60}, {}, {}, {}, true, 5);
    Expect(resumed.cached_prompt_tokens() == 3,
           "changed assistant framing retains all stable prompt tokens");
    resumed.Invalidate();
  }
  TextRunnerPool restarted(runner, 1, disk_cache);
  auto restored = restarted.Acquire({1, 2, 3, 50, 51, 60}, {}, {}, {}, true, 5);
  Expect(restored.cache_disk_hit() && restored.cached_prompt_tokens() == 3,
         "interrupted stable chat prefix survives server restart");
  restored.Invalidate();

  // Full-prompt entries written by older servers must not prevent creating
  // the shorter, stable checkpoint on the next request.
  TextRunnerPool legacy(runner, 1);
  auto old = legacy.Acquire({1, 2, 3, 40, 41});
  old.Prefill(64);
  old.Commit();
  auto migrated = legacy.Acquire({1, 2, 3, 40, 41}, {}, {}, {}, true, 3);
  Expect(!migrated.cache_hit(),
         "legacy mutable-suffix snapshot cannot bypass the stable boundary");
  Expect(migrated.Prefill(64).consumed_tokens == 3,
         "legacy entry is replaced by a stable chat checkpoint");
  migrated.Cancel();
  auto next = legacy.Acquire({1, 2, 3, 50, 51, 60}, {}, {}, {}, true, 5);
  Expect(next.cached_prompt_tokens() == 3,
         "migrated checkpoint survives changed assistant framing");
  next.Invalidate();
}

void TestWarmChatCheckpointsStopAtTheStableBoundary() {
  auto stats = std::make_shared<FakeStats>();
  TextRunnerPool pool(std::make_shared<SnapshotRunner>(stats), 1);
  Expect(pool.capacity() == 1 && stats->states_created == 1,
         "extra checkpoint entries do not allocate execution sessions");
  auto root = pool.Acquire({1, 2, 3, 40, 41}, {}, {}, {}, true, 3);
  Expect(root.Prefill(64).consumed_tokens == 3,
         "cold chat retains the stable fallback before assistant framing");
  Expect(root.Prefill(64).decode_ready, "cold chat completes the suffix");
  const auto first = root.SelectNext().token;
  root.Advance();
  root.Commit();

  auto continuation =
      pool.Acquire({1, 2, 3, 40, 41, first, 7, 40, 41}, {}, {}, {}, true, 7);
  Expect(continuation.cached_prompt_tokens() == 6 &&
             continuation.cache_restore_bytes() == 0,
         "retained reasoning reuses generated tokens without a restore");
  // The warm turn stops once at its own stable boundary so that boundary is
  // checkpointed. Without that stop the conversation keeps falling back to
  // this turn's frontier for every later turn that rewrites the assistant.
  const auto step = continuation.Prefill(64);
  Expect(step.consumed_tokens == 1 && !step.decode_ready,
         "warm prefill stops at the stable boundary before assistant framing");
  const auto framing = continuation.Prefill(64);
  Expect(framing.consumed_tokens == 2 && framing.decode_ready,
         "assistant framing completes in the following pass");
  const auto second = continuation.SelectNext().token;
  continuation.Advance();
  continuation.Commit();

  auto repeated =
      pool.Acquire({1, 2, 3, 40, 41, first, 7, 40, 41}, {}, {}, {}, true, 7);
  Expect(repeated.cached_prompt_tokens() == 9 && repeated.prefill_complete(),
         "identical thinking prompt reuses the full prompt checkpoint");
  Expect(repeated.SelectNext().token == second,
         "the full checkpoint preserves greedy selection");
  repeated.Advance();
  repeated.Commit();

  // Empty reasoning changes 40,41 into 50,51 in the replayed assistant.
  auto dropped = pool.Acquire({1, 2, 3, 40, 41, first, 7, 50, 51, 8, 40, 41},
                              {}, {}, {}, true, 10);
  Expect(dropped.cached_prompt_tokens() == 7,
         "omitted reasoning resumes from the previous turn's stable boundary "
         "rather than the frontier before it");
  Expect(!dropped.Prefill(64).decode_ready,
         "the rewritten turn stops at its own boundary in turn");
  Expect(dropped.Prefill(64).decode_ready,
         "omitted reasoning prefills the remaining suffix");
  dropped.Cancel();
}

void TestHistoryEditsRestoreIntermediateCheckpoints() {
  class LongSnapshotRunner final : public SnapshotRunner {
  public:
    using SnapshotRunner::SnapshotRunner;
    TextRunnerDescriptor Descriptor() const override {
      auto descriptor = SnapshotRunner::Descriptor();
      descriptor.max_context = 32768;
      return descriptor;
    }
  };
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<LongSnapshotRunner>(stats, 64, 256, 4096);
  TextRunnerPool pool(runner, 1);
  std::vector<TextRunnerToken> prompt(10000, 1);
  auto original = pool.Acquire(prompt, {}, {}, {}, true, 9900);
  while (!original.prefill_complete())
    (void)original.Prefill(32768);
  original.Commit();
  const auto captures = stats->snapshot_captures;

  auto unchanged = pool.Acquire(prompt, {}, {}, {}, true, 9900);
  Expect(unchanged.prefill_complete() &&
             unchanged.cached_prompt_tokens() == prompt.size(),
         "complete prompt retries still reuse every token");
  unchanged.Commit();
  Expect(stats->snapshot_captures == captures,
         "an unchanged retry does not recapture intermediate state");

  prompt[9000] = 2;
  auto late_edit = pool.Acquire(prompt, {}, {}, {}, true, 9900);
  Expect(late_edit.cache_hit() && late_edit.cached_prompt_tokens() == 8192,
         "late edits resume from the nearest earlier intermediate checkpoint");
  while (!late_edit.prefill_complete())
    (void)late_edit.Prefill(32768);
  late_edit.Commit();

  prompt[4500] = 3;
  auto earlier_edit = pool.Acquire(prompt, {}, {}, {}, true, 9900);
  Expect(
      earlier_edit.cache_hit() && earlier_edit.cached_prompt_tokens() == 4096,
      "committing a late edit preserves earlier usable checkpoints");
  earlier_edit.Invalidate();
  Expect(stats->states_created == 1,
         "intermediate checkpoint entries allocate no extra execution states");

  auto limited_stats = std::make_shared<FakeStats>();
  TextRunnerPool limited_pool(
      std::make_shared<LongSnapshotRunner>(limited_stats, 64, 256,
                                           3 * sizeof(FakeSnapshot)),
      1);
  std::vector<TextRunnerToken> root_prompt(1000, 1);
  auto root = limited_pool.Acquire(root_prompt);
  (void)root.Prefill(32768);
  root.Commit();
  std::vector<TextRunnerToken> extension(10000, 1);
  auto continued = limited_pool.Acquire(extension, {}, {}, {}, true, 9900);
  while (!continued.prefill_complete())
    (void)continued.Prefill(32768);
  continued.Commit();
  extension[1500] = 2;
  auto branched = limited_pool.Acquire(extension, {}, {}, {}, true, 9900);
  Expect(branched.cached_prompt_tokens() == root_prompt.size(),
         "intermediate admission never evicts the reused branching fallback");
  branched.Invalidate();

  auto cancel_stats = std::make_shared<FakeStats>();
  TextRunnerPool cancel_pool(
      std::make_shared<LongSnapshotRunner>(cancel_stats, 64, 256, 4096), 1);
  auto interrupted =
      cancel_pool.Acquire(std::vector<TextRunnerToken>(10000, 1));
  (void)interrupted.Prefill(32768);
  (void)interrupted.Prefill(1024);
  interrupted.Cancel();
  auto resumed = cancel_pool.Acquire(std::vector<TextRunnerToken>(10000, 1));
  Expect(resumed.cached_prompt_tokens() == 2048,
         "cancellation retains completed intermediate state, not partial work");
  resumed.Invalidate();

  auto short_stats = std::make_shared<FakeStats>();
  TextRunnerPool short_pool(
      std::make_shared<LongSnapshotRunner>(short_stats, 64, 256, 4096), 1);
  std::vector<TextRunnerToken> short_prompt(7900, 1);
  auto short_root = short_pool.Acquire(short_prompt);
  while (!short_root.prefill_complete())
    (void)short_root.Prefill(32768);
  short_root.Commit();
  const auto before_short = short_stats->snapshot_captures;
  short_stats->prefill_spans.clear();
  short_prompt.resize(8400, 1);
  auto short_turn = short_pool.Acquire(short_prompt);
  Expect(short_turn.cached_prompt_tokens() == 7900,
         "short continuation starts from the previous frontier");
  Expect(short_turn.Prefill(32768).decode_ready,
         "crossing a nearby grid point does not split a short continuation");
  short_turn.Commit();
  Expect(short_stats->prefill_spans == std::vector<std::size_t>{500} &&
             short_stats->snapshot_captures == before_short + 1,
         "short continuation captures only its completed prompt");
  short_prompt[7800] = 2;
  auto short_edit = short_pool.Acquire(short_prompt);
  Expect(short_edit.cached_prompt_tokens() == 6144,
         "skipping a redundant warm checkpoint retains earlier edit recovery");
  short_edit.Invalidate();

  auto aligned_stats = std::make_shared<FakeStats>();
  TextRunnerPool aligned_pool(
      std::make_shared<LongSnapshotRunner>(aligned_stats, 64, 256, 4096), 1);
  auto aligned_root =
      aligned_pool.Acquire(std::vector<TextRunnerToken>(1000, 1));
  (void)aligned_root.Prefill(32768);
  aligned_root.Commit();
  std::vector<TextRunnerToken> aligned_prompt(5000, 1);
  auto aligned = aligned_pool.Acquire(aligned_prompt, {}, {}, {}, true, 4096);
  while (!aligned.prefill_complete())
    (void)aligned.Prefill(32768);
  aligned.Commit();
  Expect(aligned_stats->snapshot_captures == 3,
         "a nearby grid point is skipped and the stable boundary is captured "
         "only once");
  aligned_prompt[4096] = 2;
  auto aligned_next =
      aligned_pool.Acquire(aligned_prompt, {}, {}, {}, true, 4096);
  Expect(aligned_next.cached_prompt_tokens() == 4096,
         "an aligned stable boundary remains reusable after assistant changes");
  aligned_next.Invalidate();

  auto tail_stats = std::make_shared<FakeStats>();
  TextRunnerPool tail_pool(
      std::make_shared<LongSnapshotRunner>(tail_stats, 64, 256, 4096), 1);
  auto near_end = tail_pool.Acquire(std::vector<TextRunnerToken>(2100, 1));
  Expect(near_end.Prefill(32768).decode_ready &&
             tail_stats->prefill_spans == std::vector<std::size_t>{2100},
         "a grid point near the prompt end does not split the final prefill");
  near_end.Invalidate();
  tail_stats->prefill_spans.clear();
  auto past_tail = tail_pool.Acquire(std::vector<TextRunnerToken>(2300, 2));
  while (!past_tail.prefill_complete())
    (void)past_tail.Prefill(32768);
  Expect(tail_stats->prefill_spans == std::vector<std::size_t>{2048, 252},
         "a grid point farther from the prompt end is still retained");
  past_tail.Invalidate();

  // The cut rows are a function of the prompt: a repeat of a prompt whose
  // grid snapshot is already stored is cut at the same rows (a pass cut at
  // a row and one that is not compute different roundings), and the stored
  // point is not copied again. Reuse off, as with cache_prompt false.
  auto repeat_stats = std::make_shared<FakeStats>();
  TextRunnerPool repeat_pool(
      std::make_shared<LongSnapshotRunner>(repeat_stats, 64, 256, 4096), 1);
  const std::vector<TextRunnerToken> repeat_prompt(2300, 3);
  std::vector<std::vector<std::size_t>> repeat_spans;
  std::vector<std::size_t> repeat_captures;
  for (int serve = 0; serve < 2; ++serve) {
    repeat_stats->prefill_spans.clear();
    const auto captures = repeat_stats->snapshot_captures;
    auto repeat = repeat_pool.Acquire(repeat_prompt, {}, {}, {}, false);
    Expect(!repeat.cache_hit(), "a request without reuse is a miss");
    while (!repeat.prefill_complete())
      (void)repeat.Prefill(32768);
    repeat.Commit();
    repeat_spans.push_back(repeat_stats->prefill_spans);
    repeat_captures.push_back(repeat_stats->snapshot_captures - captures);
  }
  Expect(repeat_spans[0] == std::vector<std::size_t>{2048, 252} &&
             repeat_spans[1] == repeat_spans[0],
         "a repeat serve cuts the prompt pass at the first serve's rows");
  Expect(repeat_captures[1] < repeat_captures[0],
         "a stored grid point is cut again but not copied again");
}

/// A runner with deterministic prefill cuts (Flint) is cut only on its own
/// plan. A different prompt in the store that shares rows past the reused
/// frontier, or a peer waiting for a shared prefix, must not add a cut: a
/// pass cut at a row and one that is not compute different roundings, so the
/// same prompt with the same frontier would get a different reply.
void TestDeterministicCutsIgnoreSharedPrefixes() {
  class LongSnapshotRunner : public SnapshotRunner {
  public:
    using SnapshotRunner::SnapshotRunner;
    TextRunnerDescriptor Descriptor() const override {
      auto descriptor = SnapshotRunner::Descriptor();
      descriptor.max_context = 32768;
      return descriptor;
    }
  };
  class DeterministicCutsRunner final : public LongSnapshotRunner {
  public:
    using LongSnapshotRunner::LongSnapshotRunner;
    TextRunnerDescriptor Descriptor() const override {
      auto descriptor = LongSnapshotRunner::Descriptor();
      descriptor.capabilities.deterministic_prefill_cuts = true;
      return descriptor;
    }
  };
  // X: 3000 rows of 1, then 2000 rows of 2. Y shares its first `shared`
  // rows with X and then diverges. Both Y prompts leave the same grid
  // checkpoint at 2048, so X restores the same frontier after either.
  std::vector<TextRunnerToken> x(3000, 1);
  x.resize(5000, 2);
  const auto serve_after = [&](bool deterministic, std::size_t shared) {
    auto stats = std::make_shared<FakeStats>();
    std::shared_ptr<TextModelRunner> runner;
    if (deterministic)
      runner = std::make_shared<DeterministicCutsRunner>(stats, 64, 256, 4096);
    else
      runner = std::make_shared<LongSnapshotRunner>(stats, 64, 256, 4096);
    TextRunnerPool pool(runner, 1);
    std::vector<TextRunnerToken> y(shared, 1);
    y.resize(3600, 5);
    auto root = pool.Acquire(y);
    while (!root.prefill_complete())
      (void)root.Prefill(32768);
    root.Commit();
    stats->prefill_spans.clear();
    auto request = pool.Acquire(x);
    const auto cached = request.cached_prompt_tokens();
    while (!request.prefill_complete())
      (void)request.Prefill(32768);
    request.Invalidate();
    return std::pair{cached, stats->prefill_spans};
  };
  const auto [short_cached, short_spans] = serve_after(true, 2100);
  const auto [long_cached, long_spans] = serve_after(true, 3000);
  Expect(
      short_cached == long_cached && long_cached != 0 &&
          long_cached + TextRunnerPool::Request::kSharedPrefixMinTokens <= 3000,
      "both serves restore the same frontier, well before the shared rows");
  Expect(long_spans == short_spans,
         "a deterministic-cuts runner is not cut at a stored prompt's "
         "divergence row");
  const auto [plain_short_cached, plain_short_spans] = serve_after(false, 2100);
  const auto [plain_long_cached, plain_long_spans] = serve_after(false, 3000);
  Expect(plain_short_cached == plain_long_cached &&
             plain_long_spans != plain_short_spans,
         "other runners still stop at the divergence row to retain it");

  // A waiting peer is offered only a row of the runner's own plan.
  const auto serve_alone = [&](const std::vector<std::size_t>& shares,
                               std::vector<std::size_t>* positions) {
    auto stats = std::make_shared<FakeStats>();
    TextRunnerPool pool(
        std::make_shared<DeterministicCutsRunner>(stats, 64, 256, 4096), 1);
    auto request = pool.Acquire(x, {}, {}, {}, false);
    for (const auto common : shares)
      positions->push_back(request.ShareCheckpoint(common));
    while (!request.prefill_complete())
      (void)request.Prefill(32768);
    request.Invalidate();
    return stats->prefill_spans;
  };
  std::vector<std::size_t> none;
  const auto alone = serve_alone({}, &none);
  std::vector<std::size_t> offered;
  const auto with_peers = serve_alone({3000, 4100}, &offered);
  Expect(offered == std::vector<std::size_t>({0, 4096}),
         "no row is added for a peer; a planned row within the slack is "
         "shared");
  Expect(with_peers == alone,
         "peers do not change a deterministic-cuts runner's passes");
}

/// The disk tier must not add a cut either: its shared-prefix boundaries are
/// a function of what the store holds (and of whether the writer was busy at
/// admission), not of the prompt, so a runner whose prefill rounding depends
/// on the pass shape would serve the same prompt with different passes -
/// different bits - depending on other conversations on the disk.
void TestDeterministicCutsIgnoreDiskSharedPrefixes() {
  class DiskLongRunner : public PersistentSnapshotRunner {
  public:
    using PersistentSnapshotRunner::PersistentSnapshotRunner;
    TextRunnerDescriptor Descriptor() const override {
      auto descriptor = PersistentSnapshotRunner::Descriptor();
      descriptor.max_context = 32768;
      return descriptor;
    }
  };
  class DeterministicCutsRunner final : public DiskLongRunner {
  public:
    using DiskLongRunner::DiskLongRunner;
    TextRunnerDescriptor Descriptor() const override {
      auto descriptor = DiskLongRunner::Descriptor();
      descriptor.capabilities.deterministic_prefill_cuts = true;
      return descriptor;
    }
  };
  // X: 3000 rows of 1, then 2000 rows of 2. Y shares X's first 3000 rows and
  // then diverges, so the store that holds Y records a boundary at 3000.
  std::vector<TextRunnerToken> x(3000, 1);
  x.resize(5000, 2);
  std::vector<TextRunnerToken> y(3000, 1);
  y.resize(3600, 5);
  const auto options = [](const std::filesystem::path& directory) {
    return TextRunnerDiskCacheOptions{.directory = directory,
                                      .capacity_bytes = 1 << 20,
                                      .staging_capacity_bytes = 1 << 16};
  };
  const auto serve_x = [&](bool deterministic,
                           const TemporaryDirectory& directory) {
    auto stats = std::make_shared<FakeStats>();
    std::shared_ptr<TextModelRunner> runner =
        deterministic
            ? std::shared_ptr<TextModelRunner>(
                  std::make_shared<DeterministicCutsRunner>(stats, "disk-cuts",
                                                            4096, 32768))
            : std::shared_ptr<TextModelRunner>(std::make_shared<DiskLongRunner>(
                  stats, "disk-cuts", 4096, 32768));
    TextRunnerPool pool(runner, 1, options(directory.path()));
    auto request = pool.Acquire(x);
    while (!request.prefill_complete())
      (void)request.Prefill(32768);
    request.Invalidate();
    return stats->prefill_spans;
  };

  TemporaryDirectory seeded;
  {
    auto stats = std::make_shared<FakeStats>();
    TextRunnerPool pool(
        std::make_shared<DiskLongRunner>(stats, "disk-cuts", 4096, 32768), 1,
        options(seeded.path()));
    auto store = pool.Acquire(y);
    while (!store.prefill_complete())
      (void)store.Prefill(32768);
    store.Commit();
  }
  TemporaryDirectory empty;
  const auto seeded_spans = serve_x(true, seeded);
  const auto empty_spans = serve_x(true, empty);
  Expect(seeded_spans == empty_spans,
         "a deterministic-cuts runner is not cut at a stored prompt's "
         "divergence row");
  const auto plain_seeded = serve_x(false, seeded);
  const auto plain_empty = serve_x(false, empty);
  Expect(plain_seeded != plain_empty,
         "other runners still stop at the stored divergence row to retain it");
}

/// A client that rewrites the assistant turn, as one that drops reasoning
/// does, diverges after the previous turn's stable boundary. Each warm turn
/// must therefore checkpoint its own boundary: if only the reused frontier is
/// retained, every later turn falls back to the same early position and the
/// re-prefilled tail grows for the rest of the conversation.
void TestWarmHitAdvancesTheStableCheckpoint() {
  auto stats = std::make_shared<FakeStats>();
  TextRunnerPool pool(std::make_shared<SnapshotRunner>(stats), 1);

  // Cold turn. The stable boundary is 3; 40,41 is the assistant framing.
  auto first = pool.Acquire({1, 2, 3, 40, 41}, {}, {}, {}, true, 3);
  Expect(!first.Prefill(64).decode_ready, "cold chat stops at its boundary");
  Expect(first.Prefill(64).decode_ready, "cold chat completes its suffix");
  const auto reply = first.SelectNext().token;
  first.Advance();
  first.Commit();

  // Warm turn replaying the assistant verbatim, then a new user turn. Its
  // stable boundary is 7, past the frontier of 6 that it reuses.
  auto second =
      pool.Acquire({1, 2, 3, 40, 41, reply, 7, 40, 41}, {}, {}, {}, true, 7);
  Expect(second.cached_prompt_tokens() == 6,
         "the warm turn resumes from the generated frontier");
  Expect(!second.Prefill(64).decode_ready,
         "the warm turn stops to checkpoint its stable boundary");
  Expect(second.Prefill(64).decode_ready, "the warm turn prefills its suffix");
  (void)second.SelectNext();
  second.Advance();
  second.Commit();

  // The client now drops the reasoning from that assistant turn, so 40,41
  // becomes 50,51 and the prompt diverges at token 7 -- exactly the previous
  // turn's stable boundary.
  auto third = pool.Acquire({1, 2, 3, 40, 41, reply, 7, 50, 51, 8, 40, 41}, {},
                            {}, {}, true, 10);
  Expect(third.cached_prompt_tokens() == 7,
         "a warm turn checkpoints its own stable boundary, not only the "
         "frontier it reused");
  Expect(!third.Prefill(64).decode_ready,
         "the rewritten turn stops at its own boundary in turn");
  Expect(third.Prefill(64).decode_ready, "the rewritten turn prefills");
  (void)third.SelectNext();
  third.Advance();
  third.Commit();

  // Dropping reasoning again must keep advancing rather than falling back to
  // the original frontier for a third time.
  auto fourth =
      pool.Acquire({1, 2, 3, 40, 41, reply, 7, 50, 51, 8, 60, 61, 11, 40, 41},
                   {}, {}, {}, true, 13);
  Expect(fourth.cached_prompt_tokens() == 10,
         "successive rewritten turns resume from the latest boundary");
  fourth.Cancel();
}

void TestChatFallbackSurvivesSnapshotBudgetPressure() {
  auto stats = std::make_shared<FakeStats>();
  auto runner =
      std::make_shared<SnapshotRunner>(stats, 64, 256, sizeof(FakeSnapshot));
  TextRunnerPool pool(runner, 1);
  auto root = pool.Acquire({1, 2, 3, 40, 41}, {}, {}, {}, true, 3);
  Expect(!root.Prefill(64).decode_ready, "cold chat stops at its fallback");
  Expect(root.Prefill(64).decode_ready, "cold chat completes prefill");
  root.CapturePromptSnapshot();
  Expect(stats->snapshot_captures == 1,
         "a full prompt is not copied when only the fallback fits");
  const auto committed = root.Commit();
  Expect(committed.snapshot_bytes == sizeof(FakeSnapshot),
         "checkpoint retention respects the original one-snapshot budget");
  auto dropped = pool.Acquire({1, 2, 3, 50, 51, 9}, {}, {}, {}, true, 5);
  Expect(dropped.cached_prompt_tokens() == 3,
         "the optional full checkpoint never evicts the required fallback");
  dropped.Invalidate();
}

void TestFullChatCheckpointRestoresWithoutSuffixPrefill() {
  TemporaryDirectory directory;
  const TextRunnerDiskCacheOptions disk_cache{.directory = directory.path(),
                                              .capacity_bytes = 8192,
                                              .staging_capacity_bytes = 4096,
                                              .min_checkpoint_step_tokens = 0};
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<PersistentSnapshotRunner>(stats, "artifact-A");
  {
    TextRunnerPool writer(runner, 1, disk_cache);
    auto prompt = writer.Acquire({1, 2, 3, 40, 41}, {}, {}, {}, true, 3);
    Expect(!prompt.Prefill(64).decode_ready, "writer saves the stable prefix");
    Expect(prompt.Prefill(64).decode_ready, "writer saves the complete prompt");
    (void)prompt.SelectNext();
    prompt.Advance();
    prompt.Commit();
  }
  TextRunnerPool reader(runner, 1, disk_cache);
  auto exact = reader.Acquire({1, 2, 3, 40, 41}, {}, {}, {}, true, 3);
  Expect(exact.cache_disk_hit() && exact.cached_prompt_tokens() == 5 &&
             exact.prefill_complete(),
         "disk restores the exact prompt instead of recomputing its suffix");
  const auto token = exact.SelectNext().token;
  exact.Advance();
  exact.Commit();
  auto repeated = reader.Acquire({1, 2, 3, 40, 41}, {}, {}, {}, true, 3);
  Expect(!repeated.cache_disk_hit() && repeated.prefill_complete(),
         "a disk-restored full prompt is retained for cheap RAM retries");
  Expect(repeated.SelectNext().token == token,
         "disk and RAM checkpoints select the same token");
  repeated.Advance();
  repeated.Commit();
  auto changed = reader.Acquire({1, 2, 3, 50, 51, 60}, {}, {}, {}, true, 5);
  Expect(changed.cache_disk_hit() && changed.cached_prompt_tokens() == 3,
         "the earlier disk fallback survives exact full-prompt restoration");
  changed.Invalidate();

  TemporaryDirectory legacy_directory;
  const TextRunnerDiskCacheOptions legacy_disk{
      .directory = legacy_directory.path(),
      .capacity_bytes = 8192,
      .staging_capacity_bytes = 4096,
      .min_checkpoint_step_tokens = 0};
  {
    TextRunnerPool writer(runner, 1, legacy_disk);
    auto old = writer.Acquire({1, 2, 3, 40, 41});
    Expect(old.Prefill(64).decode_ready,
           "legacy writer saves only the full prompt");
    old.Commit();
  }
  TextRunnerPool migrated(runner, 1, legacy_disk);
  auto old = migrated.Acquire({1, 2, 3, 40, 41}, {}, {}, {}, true, 3);
  Expect(!old.cache_hit(),
         "a legacy full-prompt file without a fallback still migrates safely");
  old.Invalidate();
}

void TestNewImageGetsAStableCheckpoint() {
  class ContextRunner final : public SnapshotRunner {
  public:
    using SnapshotRunner::SnapshotRunner;
    void SetPromptContext(
        TextRunnerState&,
        std::shared_ptr<const superroc::server::TextPromptContext>)
        const override {}
  };
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<ContextRunner>(stats, 64, 256, 1024);
  TextRunnerPool pool(runner, 1);
  {
    auto text = pool.Acquire({1, 2, 3, 40, 41}, {}, {}, {}, true, 3);
    while (!text.prefill_complete())
      (void)text.Prefill(64);
    text.Commit();
  }
  auto image = std::make_shared<superroc::server::TextPromptContext>();
  image->cache_identity = {10};
  image->cache_prefixes = {{5, {}}};
  const std::vector<TextRunnerToken> prompt{1, 2, 3, 50, 51, 60, 61, 40, 41};
  {
    auto appended = pool.Acquire(prompt, {}, {}, image, true, 7);
    Expect(appended.cached_prompt_tokens() == 3,
           "new image restores the preceding text checkpoint");
    Expect(!appended.Prefill(64).decode_ready,
           "new image stops before mutable assistant framing");
    Expect(appended.Prefill(64).decode_ready,
           "assistant framing completes after saving the image checkpoint");
    appended.Commit();
  }
  {
    auto retry = pool.Acquire(prompt, {}, {}, image, true, 7);
    Expect(retry.prefill_complete() && retry.cached_prompt_tokens() == 9,
           "exact image retry keeps its complete prompt checkpoint");
    retry.Commit();
  }
  {
    auto followup = pool.Acquire({1, 2, 3, 50, 51, 60, 61, 52, 53, 40, 41}, {},
                                 {}, image, true, 9);
    Expect(followup.cached_prompt_tokens() == 7,
           "rewritten assistant framing does not reprocess the earlier image");
    Expect(!followup.Prefill(64).decode_ready,
           "the warm turn stops to checkpoint its own stable boundary");
    Expect(followup.Prefill(64).decode_ready,
           "assistant framing completes after the boundary is saved");
    followup.Commit();
  }
}

void TestSharedPrefixIsLearnedAndRestoredAcrossConversations() {
  TemporaryDirectory directory;
  const TextRunnerDiskCacheOptions disk_cache{
      .directory = directory.path(),
      .capacity_bytes = 8192,
      .staging_capacity_bytes = 4096,
      .shared_prefix_min_tokens = 2,
      .shared_prefix_max_boundaries = 4,
  };
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<PersistentSnapshotRunner>(
      stats, "artifact-A", sizeof(FakeSnapshot) - 1);
  // Conversation A: system prefix {7, 7, 7} plus its own turn.
  {
    TextRunnerPool pool(runner, 1, disk_cache);
    auto request = pool.Acquire({7, 7, 7, 1, 2});
    Expect(!request.cache_hit(), "first conversation is cold");
    Expect(request.Prefill(8).consumed_tokens == 5,
           "nothing is shared yet, so prefill runs uninterrupted");
    const auto commit = request.Commit();
    Expect(commit.shared_prefix_snapshots == 0,
           "no shared prefix exists after one conversation");
  }

  // Conversation B shares only the system prefix. Prefill stops there so the
  // prefix is persisted for the next conversation.
  {
    TextRunnerPool pool(runner, 1, disk_cache);
    auto request = pool.Acquire({7, 7, 7, 3, 4, 5});
    Expect(!request.cache_hit(), "second conversation still has no prefix");
    const auto first = request.Prefill(8);
    Expect(first.consumed_tokens == 3 && !first.decode_ready,
           "prefill stops at the learned shared prefix");
    const auto second = request.Prefill(8);
    Expect(second.consumed_tokens == 3 && second.decode_ready,
           "prefill resumes after the boundary");
    const auto commit = request.Commit();
    Expect(commit.shared_prefix_snapshots == 1 &&
               commit.shared_prefix_bytes > 0 && commit.shared_prefix_ms >= 0.0,
           "the shared prefix was written once during prefill");
  }

  // Conversation C restores the shared prefix and prefills only its turn.
  {
    TextRunnerPool pool(runner, 1, disk_cache);
    auto exact = pool.Acquire({7, 7, 7});
    Expect(exact.cache_disk_hit() && exact.prefill_complete() &&
               exact.SelectNext().token == 90,
           "an exact shared-prefix restore has a current decode frontier");
    exact.Invalidate();
    auto request = pool.Acquire({7, 7, 7, 9});
    Expect(request.cache_hit() && request.cache_disk_hit() &&
               request.cached_prompt_tokens() == 3,
           "third conversation restores the shared prefix from disk");
    const auto step = request.Prefill(8);
    Expect(step.consumed_tokens == 1 && step.decode_ready,
           "only the conversation's own turn is prefilled");
    const auto commit = request.Commit();
    Expect(commit.shared_prefix_snapshots == 0,
           "a restored prefix is not written again");
  }
}

void TestRamLearnsDivergenceBoundaries() {
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<PersistentSnapshotRunner>(
      stats, "ram-boundary", std::size_t{1} << 20, 4096);
  TextRunnerPool pool(runner, 1);
  // Conversations share a system prompt, then each has its own tail. Below
  // 2048 tokens no grid checkpoint exists, so only learning can help.
  const auto conversation = [](std::size_t shared, TextRunnerToken tail) {
    std::vector<TextRunnerToken> prompt;
    for (std::size_t index = 0; index < shared; ++index)
      prompt.push_back(static_cast<TextRunnerToken>(100 + index % 50));
    for (TextRunnerToken index = 0; index < 600; ++index)
      prompt.push_back(tail + index);
    return prompt;
  };
  const auto run = [&](const std::vector<TextRunnerToken>& prompt) {
    auto request = pool.Acquire(prompt);
    const auto cached = request.cached_prompt_tokens();
    std::vector<std::size_t> steps;
    while (!request.prefill_complete())
      steps.push_back(request.Prefill(4096).consumed_tokens);
    (void)request.Commit();
    return std::pair{cached, steps};
  };

  const auto [first_cached, first_steps] = run(conversation(1000, 10000));
  Expect(first_cached == 0 && first_steps == std::vector<std::size_t>{1600},
         "the first conversation has nothing to share");
  const auto [second_cached, second_steps] = run(conversation(1000, 20000));
  Expect(second_cached == 0 &&
             second_steps == std::vector<std::size_t>({1000, 600}),
         "the second conversation stops at the divergence point to retain it");
  const auto [third_cached, third_steps] = run(conversation(1000, 30000));
  Expect(third_cached == 1000 && third_steps == std::vector<std::size_t>{600},
         "later conversations restore the learned boundary exactly");
  const auto [short_cached, short_steps] = run(conversation(300, 40000));
  Expect(short_cached == 0 && short_steps == std::vector<std::size_t>{900},
         "a short shared prefix is not worth an extra checkpoint");
  // An edit near the end diverges inside this request's own final tokens;
  // its stable checkpoint covers that, so no extra copy is taken.
  auto edited = conversation(1000, 30000);
  edited.back() += 1;
  auto request = pool.Acquire(edited);
  Expect(request.cached_prompt_tokens() == 1000 &&
             request.Prefill(4096).consumed_tokens == 600,
         "a late divergence does not stop prefill for another checkpoint");
  request.Invalidate();
}

void TestLearnedBoundarySurvivesExactRepublication() {
  // A request for exactly the learned prefix publishes the same tokens again.
  // Uncached, it replaces the learned checkpoint, in place or, with a full
  // budget, after admission reclaims the old copy. Either way the copy must
  // stay a branch point, or it ranks as redundant once the older branch is
  // gone and the next new branch retires it.
  for (const auto [full, reuse] :
       {std::pair{false, true}, std::pair{false, false}, std::pair{true, true},
        std::pair{true, false}}) {
    auto stats = std::make_shared<FakeStats>();
    // Room for five snapshots, so unrelated prompts force evictions, or for
    // three, so republication itself must evict.
    auto runner = std::make_shared<PersistentSnapshotRunner>(
        stats, "republished-boundary", (full ? 3 : 5) * sizeof(FakeSnapshot),
        4096);
    TextRunnerPool pool(runner, 1);
    const std::vector<TextRunnerToken> shared(1000, 100);
    const auto run = [&](std::vector<TextRunnerToken> prompt,
                         bool reuse_prompt = true) {
      auto request = pool.Acquire(std::move(prompt), {}, {}, {}, reuse_prompt);
      const auto cached = request.cached_prompt_tokens();
      while (!request.prefill_complete())
        (void)request.Prefill(4096);
      (void)request.Commit();
      return cached;
    };
    const auto branch = [&](TextRunnerToken tail) {
      auto prompt = shared;
      prompt.insert(prompt.end(), 600, tail);
      return prompt;
    };
    (void)run(branch(10000));
    (void)run(branch(20000));  // Learns the branch point after 1000 tokens.
    if (full)
      (void)run({9, 9, 9});  // Fills the budget and evicts the older branch.
    (void)run(shared, reuse);
    if (!full) {
      for (const TextRunnerToken token : {9U, 8U, 7U, 6U})
        (void)run({token, token, token});
    }
    Expect(run(branch(30000)) == 1000,
           "republishing the learned prefix keeps it a branch point");
    Expect(run(branch(40000)) == 1000,
           "a new branch does not retire the republished branch point");
  }
}

void TestCoincidentCacheBoundariesShareOneCopy() {
  for (const bool stable : {false, true}) {
    TemporaryDirectory directory;
    const TextRunnerDiskCacheOptions disk_cache{
        .directory = directory.path(),
        .capacity_bytes = 1024 * 1024,
        .staging_capacity_bytes = 64 * 1024,
        .shared_prefix_min_tokens = 2048,
    };
    auto stats = std::make_shared<FakeStats>();
    auto runner = std::make_shared<PersistentSnapshotRunner>(
        stats, "artifact-A", 1024, 4096);
    std::vector<TextRunnerToken> prompt(2050, 7);
    prompt[2048] = 1;
    {
      TextRunnerPool pool(runner, 1, disk_cache);
      auto source = pool.Acquire(prompt);
      while (!source.prefill_complete())
        (void)source.Prefill(4096);
      source.Commit();
    }
    prompt[2048] = 2;
    {
      TextRunnerPool pool(runner, 1, disk_cache);
      auto branch = pool.Acquire(prompt, {}, {}, {}, true, stable ? 2048 : 0);
      const auto before = stats->snapshot_captures;
      Expect(branch.Prefill(4096).consumed_tokens == 2048,
             "disk boundary coincides with a history or stable checkpoint");
      Expect(branch.Prefill(4096).consumed_tokens == 2 &&
                 stats->snapshot_captures == before + 1,
             "one immutable copy serves both coincident boundaries");
      branch.Commit();
    }
    prompt[2048] = 3;
    {
      TextRunnerPool pool(runner, 1, disk_cache);
      auto restored = pool.Acquire(prompt);
      Expect(restored.cache_disk_hit() &&
                 restored.cached_prompt_tokens() == 2048 &&
                 restored.Prefill(4096).consumed_tokens == 2,
             "the shared copy survives a restart with its exact position");
      restored.Commit();
    }
  }
}

void TestDiskOnlyCaptureReservesBudgetBeforeCommit() {
  TemporaryDirectory directory;
  auto stats = std::make_shared<FakeStats>();
  const std::string identity = "artifact-A";
  auto runner = std::make_shared<PersistentSnapshotRunner>(
      stats, identity, sizeof(FakeSnapshot) - 1);
  std::binary_semaphore entered(0), release(0);
  runner->before_serialize = [&] {
    entered.release();
    release.acquire();
  };
  // Size the staging budget from the store's own format so it holds exactly
  // one file for this fixture, whatever the on-disk format is. A hard-coded
  // constant sized for the version-1 file stopped admitting version-2 files
  // the moment the chunk table added overhead. The identity is the runner's
  // final one: it carries the engine-build line on top of the fixture text.
  const std::size_t one_file_bytes =
      superroc::server::ContinuationDiskStore::FileBytesFor(
          runner->Descriptor()
              .persistence->compatibility_identity.size(),
          /*token_count=*/3, kPersistentSnapshotPayloadBytes);
  TextRunnerPool pool(runner, 2,
                      TextRunnerDiskCacheOptions{
                          .directory = directory.path(),
                          .capacity_bytes = 4096,
                          .staging_capacity_bytes = one_file_bytes,
                      });
  auto first = pool.Acquire({1, 2, 3});
  (void)first.Prefill(3);
  first.CapturePromptSnapshot();
  Expect(entered.try_acquire_for(std::chrono::seconds(2)),
         "disk-only prompt is queued immediately after capture");
  auto second = pool.Acquire({4, 5, 6});
  (void)second.Prefill(3);
  second.CapturePromptSnapshot();
  const auto second_commit = second.Commit();
  Expect(stats->snapshot_captures == 1 && second_commit.disk_queued_bytes == 0,
         "pending disk-only state prevents another unbudgeted capture");
  release.release();
  Expect(first.Commit().disk_queued_bytes != 0,
         "request reports its earlier background persistence admission");
}

void TestDiskPreflightAvoidsUnusableCapture() {
  TemporaryDirectory directory;
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<PersistentSnapshotRunner>(
      stats, "artifact-A", sizeof(FakeSnapshot) - 1);
  TextRunnerPool pool(runner, 1,
                      TextRunnerDiskCacheOptions{
                          .directory = directory.path(),
                          .capacity_bytes = 4096,
                          .staging_capacity_bytes = 96,
                      });
  auto request = pool.Acquire({1, 2, 3});
  (void)request.Prefill(3);
  const auto commit = request.Commit();
  Expect(stats->snapshot_captures == 0 && commit.disk_queued_bytes == 0,
         "disk staging refusal happens before snapshot capture");
}

void TestMeasuredStateIsReconciledWithClaim() {
  auto stats = std::make_shared<FakeStats>();
  bool rejected = false;
  try {
    auto runner = std::make_shared<FakeRunner>(stats, 65, 256);
    TextRunnerPool pool(runner, 1);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  Expect(rejected, "measured state cannot exceed its proposed allocation");
  Expect(stats->states_created == 1,
         "measured resource check runs immediately after allocation");
}

void TestSnapshotBudgetRefusalDoesNotFailCompletedRequest() {
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<SnapshotRunner>(stats, 64, 256,
                                                 sizeof(FakeSnapshot) - 1);
  TextRunnerPool pool(runner, 1);

  auto request = pool.Acquire({1, 2, 3});
  Expect(request.Prefill(3).decode_ready,
         "request completes before optional snapshot retention");
  const auto commit = request.Commit();
  Expect(commit.snapshot_bytes == 0 && commit.snapshot_ms == 0.0,
         "budget refusal succeeds without reporting a retained snapshot");
  Expect(stats->snapshot_size_queries == 1 && stats->snapshot_captures == 0,
         "cache admission happens before snapshot allocation");

  auto extension = pool.Acquire({1, 2, 3, 4});
  Expect(extension.cache_hit() && extension.cached_prompt_tokens() == 3 &&
             extension.cache_restore_bytes() == 0,
         "live state remains reusable when snapshot admission is refused");
  extension.Invalidate();
}

class FlakySnapshotRunner final : public SnapshotRunner {
public:
  using SnapshotRunner::SnapshotRunner;

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    ++stats_->snapshot_captures;
    if (stats_->snapshot_captures == 1) {
      throw std::runtime_error("synthetic snapshot capture failure");
    }
    const auto& fake = RequireFakeState(state);
    return std::make_unique<FakeSnapshot>(fake.position, fake.decode_count,
                                          fake.frontier);
  }
};

void TestSnapshotCaptureFailureReleasesReservationAndKeepsRequestSuccessful() {
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<FlakySnapshotRunner>(stats);
  TextRunnerPool pool(runner, 1);

  {
    auto first = pool.Acquire({1, 2, 3});
    Expect(first.Prefill(3).decode_ready, "first request reaches checkpoint");
    const auto commit = first.Commit();
    Expect(commit.snapshot_bytes == 0 && commit.snapshot_ms >= 0.0,
           "snapshot exception does not fail the completed request");
  }

  {
    auto second = pool.Acquire({4, 5});
    Expect(!second.cache_hit(), "failed capture retained no partial entry");
    Expect(second.Prefill(2).decode_ready,
           "second request executes normally after capture failure");
    const auto commit = second.Commit();
    Expect(commit.snapshot_bytes == sizeof(FakeSnapshot),
           "released reservation admits a later successful snapshot");
  }

  auto extension = pool.Acquire({4, 5, 6});
  Expect(extension.cache_hit() && extension.cached_prompt_tokens() == 2,
         "later retained snapshot restores after the failed attempt");
  extension.Invalidate();
}

/// Evicting a retained prefix because the entry table is full is not routine:
/// it means the server is configured below its workload and is doing avoidable
/// full re-prefills. It must be visible, unlike exact replacement.
void TestEntryCapacityEvictionIsLogged() {
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<SnapshotRunner>(stats, 64, 256, 8192);
  // Checkpoint records are bounded independently of execution sessions.
  TextRunnerPool pool(runner, 1);

  for (std::size_t i = 0;
       i <= superroc::server::TextRunnerRamCacheOptions::kMaxEntries; ++i) {
    const std::vector<TextRunnerToken> prefix{
        static_cast<TextRunnerToken>(i + 1), 0};
    auto request = pool.Acquire(prefix);
    Expect(request.Prefill(prefix.size()).decode_ready,
           "each distinct prefix reaches its snapshot boundary");
    (void)request.SelectNext();
    request.Advance();
    Expect(request.Commit().snapshot_bytes == sizeof(FakeSnapshot),
           "each distinct prefix retains a snapshot");
  }

  // The first prefix was evicted, so it can no longer be reused.
  auto evicted = pool.Acquire({1, 0});
  Expect(!evicted.cache_hit(),
         "the oldest retained prefix is gone once the entries are full");
  evicted.Invalidate();
}

void TestSnapshotCacheCapacityIsReportedAtStartup() {
  using superroc::server::TextRunnerRamCacheOptions;
  // With the floor off the pool reports main's numbers: the claim-derived
  // static cap bounded by host headroom (cgroup included). Small claims pin
  // exact values (the host provably cannot bind under a 1 GiB margin);
  // larger ones pin upper bounds, and TestFloorOffMatchesMainNumbers pins
  // the host binding itself.
  constexpr std::size_t kMargin = std::size_t{1} << 30;
  for (const std::optional<std::size_t> ceiling :
       {std::optional<std::size_t>{}, std::optional{std::size_t{128} << 30}}) {
    for (const std::size_t budget :
         {std::size_t{0}, std::size_t{256}, std::size_t{64} << 30}) {
      for (const std::size_t requested :
           {std::size_t{0}, std::size_t{64}, std::size_t{48} << 30,
            std::size_t{96} << 30}) {
        for (const std::size_t sessions : {1U, 2U}) {
          auto stats = std::make_shared<FakeStats>();
          auto runner =
              std::make_shared<SnapshotRunner>(stats, 64, 256, budget);
          runner->retained_snapshot_ceiling_bytes = ceiling;
          const auto host_budget = superroc::server::HostSnapshotBudgetBytes();
          const auto host_ceiling =
              superroc::server::HostSnapshotCeilingBytes();
          std::ostringstream startup_log;
          auto* previous = std::clog.rdbuf(startup_log.rdbuf());
          {
            TextRunnerPool pool(
                runner, sessions, std::nullopt,
                {.capacity_bytes = requested, .floor_bytes = 0});
          }
          std::clog.rdbuf(previous);
          const auto output = startup_log.str();
          const auto event = output.find("event=snapshot_cache_configured ");
          Expect(event != std::string::npos, "startup reports snapshot limits");
          Expect(output.find("event=snapshot_cache_configured ", event + 1) ==
                     std::string::npos,
                 "startup reports snapshot limits once");
          const auto line =
              output.substr(event, output.find('\n', event) - event);
          const auto field = [&](std::string_view name) {
            const auto start = line.find(name);
            Expect(start != std::string::npos,
                   "startup reports the requested field");
            std::istringstream value(line.substr(start + name.size()));
            std::size_t bytes = 0;
            Expect(static_cast<bool>(value >> bytes),
                   "startup byte field is numeric");
            return bytes;
          };
          const auto automatic =
              std::min(budget, TextRunnerRamCacheOptions::kAutomaticMaxBytes);
          const auto maximum = ceiling.value_or(budget);
          const auto static_cap =
              requested == 0 ? automatic : std::min(requested, maximum);
          Expect(field("sessions=") == sessions &&
                     field("snapshot_entries=") == 128,
                 "startup reports actual session and entry limits");
          Expect(line.find(" basis=static") != std::string::npos,
                 "floor off reports the static basis");
          Expect(line.find("static_cap_bytes") == std::string::npos,
                 "the duplicate static cap field is gone");
          Expect(field("automatic_bytes=") <= automatic &&
                     field("max_bytes=") <= maximum &&
                     field("capacity_bytes=") <= static_cap,
                 "floor off never exceeds the claim-derived static cap");
          if (automatic + kMargin <= host_budget &&
              maximum + kMargin <= host_ceiling) {
            Expect(field("automatic_bytes=") == automatic &&
                       field("max_bytes=") == maximum &&
                       field("capacity_bytes=") == static_cap,
                   "small claims pin main's exact numbers");
          }
          Expect(output.find("retained_conversations") == std::string::npos,
                 "startup does not present session count as conversation "
                 "capacity");
          Expect(stats->states_created == sessions,
                 "checkpoint record capacity never creates extra execution "
                 "states");
        }
      }
    }
  }
}

void TestMeminfoAvailableExcludesFreeCma() {
  using superroc::server::MeminfoAvailableBytes;
  constexpr std::uint64_t kib = 1024;
  // Ubuntu 26.04's KHO scratch reports free CMA pages with CmaTotal 0.
  Expect(MeminfoAvailableBytes("MemTotal:       131072000 kB\n"
                               "MemAvailable:   100000000 kB\n"
                               "CmaTotal:               0 kB\n"
                               "CmaFree:         13034628 kB\n") ==
             (100000000 - 13034628) * kib,
         "free CMA pages are not available for snapshots");
  Expect(MeminfoAvailableBytes("MemAvailable:   8000000 kB\n") == 8000000 * kib,
         "MemAvailable is used unchanged without a CmaFree line");
  Expect(
      MeminfoAvailableBytes("CmaFree:  9000 kB\nMemAvailable:  4000 kB\n") == 0,
      "free CMA beyond MemAvailable saturates at zero");
  Expect(!MeminfoAvailableBytes("MemTotal:  4000 kB\nCmaFree:  10 kB\n"),
         "missing MemAvailable keeps the caller's fallback");
}

void TestCgroupAvailableCountsReclaimableCache() {
  namespace fs = std::filesystem;
  using superroc::server::CgroupAvailableBytes;
  constexpr std::uint64_t gib = std::uint64_t{1} << 30;
  const auto root = fs::temp_directory_path() /
                    ("superroc_cgroup_test_" + std::to_string(::getpid()));
  fs::remove_all(root);
  const auto write = [&](const fs::path& dir, const char* name,
                         const std::string& text) {
    fs::create_directories(root / dir);
    std::ofstream(root / dir / name) << text << "\n";
  };
  const auto level = [&](const fs::path& dir, const std::string& max,
                         std::uint64_t current,
                         std::optional<std::uint64_t> inactive_file) {
    write(dir, "memory.max", max);
    write(dir, "memory.current", std::to_string(current));
    fs::remove(root / dir / "memory.stat");
    if (inactive_file)
      write(dir, "memory.stat",
            "anon 1\ninactive_file " + std::to_string(*inactive_file) +
                "\nactive_file 5");
  };
  const std::string member = "0::/pod/ctr\n";
  const auto host = 500 * gib;

  level("pod/ctr", std::to_string(80 * gib), 79 * gib, 32 * gib);
  Expect(CgroupAvailableBytes(root, member, host) == 33 * gib,
         "inactive file pages count as available");
  Expect(CgroupAvailableBytes(root, member, 10 * gib) == 10 * gib,
         "host MemAvailable still bounds the result");

  level("pod/ctr", std::to_string(80 * gib), 79 * gib, std::nullopt);
  Expect(CgroupAvailableBytes(root, member, host) == 1 * gib,
         "missing memory.stat keeps memory.current as used");
  const auto stat = [&](const std::string& text) {
    write("pod/ctr", "memory.stat", text);
  };
  level("pod/ctr", std::to_string(80 * gib), 79 * gib, 32 * gib);
  stat("anon 1\nactive_file 5\n");
  Expect(CgroupAvailableBytes(root, member, host) == 1 * gib,
         "memory.stat without inactive_file keeps memory.current as used");
  stat("inactive_file " + std::to_string(32 * gib) + "\nfile_dirty lots\n");
  Expect(CgroupAvailableBytes(root, member, host) == 1 * gib,
         "a malformed memory.stat value is ignored");
  stat("inactive_file notanumber\n");
  Expect(CgroupAvailableBytes(root, member, host) == 1 * gib,
         "a malformed inactive_file value is ignored");
  stat("inactive_file " + std::to_string(32 * gib) + "\nfile_dirty " +
       std::to_string(3 * gib) + "\nfile_writeback " + std::to_string(1 * gib) +
       "\n");
  Expect(CgroupAvailableBytes(root, member, host) == 29 * gib,
         "dirty and writeback pages stay charged");
  stat("inactive_file " + std::to_string(2 * gib) + "\nfile_dirty " +
       std::to_string(5 * gib) + "\n");
  Expect(CgroupAvailableBytes(root, member, host) == 1 * gib,
         "dirty pages beyond inactive_file reclaim nothing");

  level("pod/ctr", std::to_string(80 * gib), 10 * gib, 32 * gib);
  Expect(CgroupAvailableBytes(root, member, host) == 80 * gib,
         "inactive file larger than current saturates");

  level("pod/ctr", std::to_string(80 * gib), 79 * gib, 32 * gib);
  level("pod", std::to_string(40 * gib), 30 * gib, 5 * gib);
  Expect(CgroupAvailableBytes(root, member, host) == 15 * gib,
         "a tighter parent limit wins");

  level("pod/ctr", "max", 79 * gib, 32 * gib);
  Expect(CgroupAvailableBytes(root, member, host) == 15 * gib,
         "an unlimited level defers to its ancestors");
  fs::remove_all(root / "pod");
  level("", "max", 79 * gib, 32 * gib);
  level("pod/ctr", "max", 79 * gib, 32 * gib);
  Expect(CgroupAvailableBytes(root, member, host) == host,
         "unlimited cgroups leave host availability unchanged");
  fs::remove_all(root);
}

void TestSnapshotStartupReportsSelectedLimits() {
  class ChangingHeadroomRunner final : public SnapshotRunner {
  public:
    using SnapshotRunner::SnapshotRunner;

    TextRunnerResourceClaim ResourceClaim() const override {
      auto claim = SnapshotRunner::ResourceClaim();
      constexpr std::size_t gib = std::size_t{1} << 30;
      // Synthetic headroom falls during state allocation, then again after
      // cache sizing. No large buffers are allocated for these resource claims.
      // Each claim follows Flash-Next's half-free / free-minus-4-GiB policy.
      const auto available = stats_->states_created == 0 ? 14 * gib
                             : post_state_claims++ == 0  ? 12 * gib
                                                         : 11 * gib;
      claim.retained_snapshot_capacity_bytes = available / 2;
      claim.retained_snapshot_ceiling_bytes =
          available - superroc::server::kHostSnapshotHeadroomBytes;
      return claim;
    }

    mutable std::size_t post_state_claims{0};
  };

  constexpr std::size_t gib = std::size_t{1} << 30;
  // With the floor off, the pool also bounds the claim by the host's live
  // memory. The synthetic 8 GiB claim below is only observable on a host
  // with room for it; on a smaller host (a hosted CI runner) skip the check.
  if (superroc::server::HostSnapshotBudgetBytes() < 7 * gib ||
      superroc::server::HostSnapshotCeilingBytes() < 9 * gib) {
    std::cout << "skip TestSnapshotStartupReportsSelectedLimits: host has "
                 "less memory than the synthetic 8 GiB claim needs\n";
    return;
  }
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<ChangingHeadroomRunner>(stats);
  std::ostringstream startup_log;
  auto* previous = std::clog.rdbuf(startup_log.rdbuf());
  {
    TextRunnerPool pool(runner, 1, std::nullopt, {.capacity_bytes = 8 * gib});
  }
  std::clog.rdbuf(previous);

  const auto output = startup_log.str();
  const auto event = output.find("event=snapshot_cache_configured ");
  Expect(event != std::string::npos, "startup reports snapshot limits");
  const auto line = output.substr(event, output.find('\n', event) - event);
  const auto field = [&](std::string_view name) {
    const auto start = line.find(name);
    Expect(start != std::string::npos, "startup reports the requested field");
    std::istringstream value(line.substr(start + name.size()));
    std::size_t bytes = 0;
    Expect(static_cast<bool>(value >> bytes), "startup byte field is numeric");
    return bytes;
  };
  const auto capacity = field("capacity_bytes=");
  const auto automatic = field("automatic_bytes=");
  const auto maximum = field("max_bytes=");
  Expect(stats->states_created == 1, "only the requested state was created");
  Expect(capacity == 8 * gib,
         "cache capacity uses the first post-allocation memory observation");
  Expect(capacity <= maximum,
         "startup maximum must not be below the selected cache capacity");
  Expect(automatic == 6 * gib && maximum == 8 * gib,
         "startup limits describe the claim that selected cache capacity");
}

void TestPreparedConstraintVocabularyKeepsGrammarBehavior() {
  // Startup preparation changes when the vocabulary is built, not
  // what it allows: one build, reused by every binding, with the same masks
  // and accepted states as a runner that builds it for its first request.
  class VocabularyRunner final : public FakeRunner {
  public:
    VocabularyRunner() : FakeRunner(std::make_shared<FakeStats>()) {}
    std::shared_ptr<const superroc::sampling::ConstraintVocabulary>
    BuildConstraintVocabulary() const override {
      ++builds;
      // Single bytes, a few multi-byte pieces and a stop token.
      static const std::vector<std::string> extra{"{\"", "\":", "\",\"",
                                                  "ab",  "12",  "\"}"};
      return std::make_shared<superroc::sampling::ConstraintVocabulary>(
          128 + extra.size() + 1, [](std::uint32_t id) {
            if (id < 128)
              return superroc::sampling::ConstraintVocabulary::Piece{
                  std::string(1, static_cast<char>(id)), false};
            if (id < 128 + extra.size())
              return superroc::sampling::ConstraintVocabulary::Piece{
                  extra[id - 128], false};
            return superroc::sampling::ConstraintVocabulary::Piece{"", true};
          });
    }
    mutable std::size_t builds{0};
  };
  const VocabularyRunner prepared;
  const VocabularyRunner lazy;
  const auto size = prepared.PrepareConstraintVocabulary();
  Expect(size == 135 && prepared.PrepareConstraintVocabulary() == size &&
             prepared.builds == 1,
         "preparation builds the vocabulary once");
  const auto grammar = superroc::sampling::JsonConstraint::Compile(
      superroc::json::parse(
          R"({"type":"object","properties":{"keyword":{"type":"string"},)"
          R"("n":{"type":"integer"}},"required":["keyword","n"],)"
          R"("additionalProperties":false})"),
      false);
  const auto other = superroc::sampling::JsonConstraint::Compile(
      superroc::json::parse(
          R"({"type":"object","properties":{},"additionalProperties":false})"),
      false);
  const auto binding = prepared.BindConstraint(grammar);
  Expect(prepared.BindConstraint(other)->vocabulary == binding->vocabulary &&
             prepared.builds == 1,
         "constrained requests reuse the prepared vocabulary");
  const auto reference = lazy.BindConstraint(grammar);
  Expect(lazy.builds == 1, "without preparation the first binding builds it");
  // {"keyword":"ab","n":12} in mixed single- and multi-byte pieces.
  const std::vector<std::uint32_t> tokens{128, 'k', 'e', 'y', 'w', 'o',
                                          'r', 'd', 129, '"', 131, 130,
                                          'n', 129, 132, '}'};
  auto state = grammar->Start();
  auto expected = grammar->Start();
  for (const auto token : tokens) {
    const auto mask = binding->Allowed(state);
    Expect(*mask == *reference->Allowed(expected) && (*mask)[token],
           "a prepared vocabulary allows the same tokens");
    state = binding->vocabulary->Accept(*grammar, state, token);
    expected = reference->vocabulary->Accept(*grammar, expected, token);
  }
  Expect(grammar->Complete(state) && grammar->Complete(expected) &&
             *binding->Allowed(state) == *reference->Allowed(expected),
         "both bindings complete the same output");
}

void TestUnconstrainedNativeToolsSkipTheGrammar() {
  // Ling3: Ling-3.0 has no constraint vocabulary. Every tool request reaches
  // the model's own template unconstrained, as in the Ling-VL build; without
  // the hook the same request is refused before generation ("model does not
  // support structured output", HTTP 400 on int 52899824).
  using namespace superroc::tokenization;
  class NativeToolsRunner final : public FakeRunner {
  public:
    explicit NativeToolsRunner(bool unconstrained)
        : FakeRunner(std::make_shared<FakeStats>()),
          unconstrained_(unconstrained) {}
    bool UnconstrainedNativeTools() const override { return unconstrained_; }

  private:
    bool unconstrained_;
  };
  const NativeToolsRunner ling(true);
  const NativeToolsRunner plain(false);
  const std::string schema =
      R"({"type":"object","properties":{"city":{"type":"string"}},)"
      R"("required":["city"],"additionalProperties":false})";
  const auto refusal = [](const ChatRequest& request,
                          const TextModelRunner& runner) {
    superroc::sampling::SamplingConfig sampling;
    try {
      (void)superroc::server::ConstrainChatRequest(request, runner, &sampling);
    } catch (const std::invalid_argument& error) {
      return std::string(error.what());
    }
    return std::string();
  };
  for (const auto choice :
       {ChatRequest::ToolChoice::kAuto, ChatRequest::ToolChoice::kRequired}) {
    for (const bool parallel : {true, false}) {
      for (const bool strict : {false, true}) {
        ChatRequest request({{ChatRole::kSystem, "Be concise."},
                             {ChatRole::kUser, "Weather in Paris?"}});
        request.tool_choice = choice;
        request.parallel_tool_calls = parallel;
        request.tools = {
            {.name = "get_weather",
             .parameters_json = schema,
             .definition_json =
                 std::string(
                     R"({"type":"function","function":{"name":"get_weather","strict":)") +
                 (strict ? "true" : "false") + R"(,"parameters":)" + schema +
                 "}}"}};
        superroc::sampling::SamplingConfig sampling;
        std::optional<superroc::sampling::JsonConstraint::ToolFormat> format;
        const auto constrained = superroc::server::ConstrainChatRequest(
            request, ling, &sampling, &format);
        Expect(
            !constrained && !sampling.constraint &&
                format == superroc::sampling::JsonConstraint::ToolFormat::kJson,
            "Ling3 tools reach the model's template with no grammar");
        Expect(refusal(request, plain) ==
                   "model does not support structured output",
               "without the hook a runner with no vocabulary refuses tools");
      }
    }
  }
  // response_format still needs a vocabulary: refused, never ignored.
  for (const bool tools : {false, true}) {
    ChatRequest request({{ChatRole::kUser, "Return JSON."}});
    request.response_format = superroc::sampling::JsonConstraint::Object();
    if (tools)
      request.tools = {{.name = "get_weather", .parameters_json = schema}};
    Expect(refusal(request, ling) == "model does not support structured output",
           "Ling3 response_format stays refused without a vocabulary");
  }
}

void TestFlintToolGrammarStartsInTheAutoPhase() {
  // Flint (RecursiveSI/flint) is not prefilled into a reasoning block: its
  // template opens "<think>" itself, so an auto-phase request keeps the
  // grammar and admits the optional reasoning block before the native call.
  using namespace superroc::tokenization;
  class FlintRunner final : public FakeRunner {
  public:
    FlintRunner() : FakeRunner(std::make_shared<FakeStats>()) {}
    superroc::sampling::JsonConstraint::ToolFormat ToolFormat() const override {
      return superroc::sampling::JsonConstraint::ToolFormat::kFlint;
    }
    std::shared_ptr<const superroc::sampling::ConstraintVocabulary>
    BuildConstraintVocabulary() const override {
      return std::make_shared<superroc::sampling::ConstraintVocabulary>(
          256, [](std::uint32_t id) {
            return superroc::sampling::ConstraintVocabulary::Piece{
                std::string(1, static_cast<char>(id)), false};
          });
    }
  };
  const FlintRunner runner;
  ChatRequest request({{ChatRole::kUser, "List the work directory."}});
  request.tool_choice = ChatRequest::ToolChoice::kAuto;
  request.tools = {
      {.name = "shell",
       .parameters_json =
           R"({"type":"object","properties":{"cmd":{"type":"string"}},)"
           R"("required":["cmd"],"additionalProperties":false})"}};
  superroc::sampling::SamplingConfig sampling;
  std::optional<superroc::sampling::JsonConstraint::ToolFormat> format;
  const auto constrained = superroc::server::ConstrainChatRequest(
      request, runner, &sampling, &format);
  Expect(constrained && sampling.constraint &&
             format == superroc::sampling::JsonConstraint::ToolFormat::kFlint,
         "Flint tool requests are constrained in the auto phase");
  const auto& grammar = *sampling.constraint->grammar;
  const auto accepts = [&](std::string_view text) {
    auto state = grammar.Start();
    for (const unsigned char byte : text) {
      state = grammar.Advance(state, byte);
      if (state.empty())
        return false;
    }
    return grammar.Complete(state);
  };
  Expect(accepts("<think>x</think><tool_call>shell<arg_key>cmd</arg_key>"
                 "<arg_value>ls</arg_value></tool_call>"),
         "Flint admits its own reasoning block before the call");
  Expect(accepts("Done."), "Flint auto mode still admits a plain answer");
  Expect(accepts("Done.<tool_call>shell<arg_key>cmd</arg_key>"
                 "<arg_value>ls</arg_value></tool_call>"),
         "Flint auto mode admits prose before a call");
  Expect(!accepts("<tool_call>shell<arg_key>cmd</arg_key>"
                  "<arg_value>ls</arg_value></tool_call>Done."),
         "Flint text after a call is refused");
}

void TestServerInstructionsAreFraming() {
  using namespace superroc::tokenization;
  class ConstraintRunner final : public FakeRunner {
  public:
    explicit ConstraintRunner(
        superroc::sampling::JsonConstraint::ToolFormat format)
        : FakeRunner(std::make_shared<FakeStats>()), format_(format) {}
    superroc::sampling::JsonConstraint::ToolFormat ToolFormat() const override {
      return format_;
    }
    std::shared_ptr<const superroc::sampling::ConstraintVocabulary>
    BuildConstraintVocabulary() const override {
      return std::make_shared<superroc::sampling::ConstraintVocabulary>(
          256, [](std::uint32_t id) {
            return superroc::sampling::ConstraintVocabulary::Piece{
                std::string(1, static_cast<char>(id)), false};
          });
    }

  private:
    superroc::sampling::JsonConstraint::ToolFormat format_;
  };
  // Only runners without a native call syntax use the JSON envelope and its
  // instruction; a native runner never switches syntax for a schema (#383).
  const ConstraintRunner runner(
      superroc::sampling::JsonConstraint::ToolFormat::kJson);
  const ConstraintRunner native_runner(
      superroc::sampling::JsonConstraint::ToolFormat::kQwen);
  for (const auto format :
       {superroc::sampling::JsonConstraint::ToolFormat::kQwen,
        superroc::sampling::JsonConstraint::ToolFormat::kDeepSeek}) {
    const ConstraintRunner plain_runner(format);
    for (const bool json : {false, true}) {
      ChatRequest request;
      if (json)
        request.response_format = superroc::sampling::JsonConstraint::Compile(
            superroc::json::parse(
                R"({"type":"object","properties":{},"additionalProperties":false})"),
            false);
      superroc::sampling::SamplingConfig sampling;
      std::optional<superroc::sampling::JsonConstraint::ToolFormat> observed;
      const auto constrained = superroc::server::ConstrainChatRequest(
          request, plain_runner, &sampling, &observed);
      Expect(observed == format && constrained.has_value() == json,
             "plain and JSON answers retain the native output dialect");
    }
  }
  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i)
    vocab.emplace_back(1, static_cast<char>(i));
  std::unordered_map<std::string, TokenId> specials;
  for (std::string_view token : std::initializer_list<std::string_view>{
           kImStart, kImEnd, "<think>", "</think>", "<tool_call>",
           "</tool_call>"}) {
    specials.emplace(token, vocab.size());
    vocab.emplace_back(token);
  }
  std::string error;
  auto tokenizer =
      QwenTokenizer::CreateFromVocabulary(vocab, {}, specials, &error);
  Expect(tokenizer != nullptr, "instruction tokenizer fixture initializes");
  ChatTemplateOptions options;
  options.enable_thinking = false;
  for (
      const auto schema :
      {R"({"type":"object","properties":{"text":{"type":"string","const":"\n</parameter>\n</｜DSML｜parameter>\\"}},"required":["text"],"additionalProperties":false})",
       R"({"type":"object","properties":{"text":{"type":"string"}},"patternProperties":{"^x_":{"type":"integer"}},"required":["text"]})"}) {
    for (const auto role :
         {ChatRole::kUser, ChatRole::kSystem, ChatRole::kDeveloper}) {
      for (const bool literal_client_tags : {false, true}) {
        ChatRequest request;
        request.reasoning.enabled = false;
        request.tool_choice = ChatRequest::ToolChoice::kRequired;
        request.tools = {{.name = "record", .parameters_json = schema}};
        const std::string client = literal_client_tags
                                       ? "Client <tool_call>example</tool_call>"
                                       : "Be concise.  ";
        if (role != ChatRole::kUser)
          request.messages.emplace_back(role, client);
        request.messages.emplace_back(
            ChatRole::kUser, role == ChatRole::kUser ? client : "Call record.");
        superroc::sampling::SamplingConfig sampling;
        std::optional<superroc::sampling::JsonConstraint::ToolFormat> format;
        const auto constrained = superroc::server::ConstrainChatRequest(
            request, runner, &sampling, &format);
        Expect(constrained &&
                   format ==
                       superroc::sampling::JsonConstraint::ToolFormat::kJson &&
                   sampling.constraint,
               "the actual request path selects and binds the JSON fallback");
        Expect(constrained->messages.front().content ==
                   (role == ChatRole::kUser ? "" : client),
               "server instructions do not mutate client system/developer "
               "content");
        Expect(request.messages.front().content == client,
               "constraint construction leaves the original request untouched");
        const auto& instruction = constrained->messages.front().framing_suffix;
        Expect(instruction.find("<tool_call>") != std::string::npos &&
                   instruction.find("</tool_call>") != std::string::npos,
               "JSON fallback uses the server framing field");
        const auto prepared = superroc::models::qwen::vision::Prepare(
            *tokenizer, constrained->messages, constrained->tools, options, {},
            8192);
        auto without = constrained->messages;
        without.front().framing_suffix.clear();
        const auto baseline = QwenChatTemplate::RenderAndTokenize(
            *tokenizer, without, constrained->tools, options);
        Expect(baseline.has_value(), "client-only template encodes");
        for (const auto* tag : {"<tool_call>", "</tool_call>"}) {
          const auto id = *tokenizer->FindSpecialToken(tag);
          Expect(
              std::count(prepared.tokens.begin(), prepared.tokens.end(), id) ==
                  std::count(baseline->begin(), baseline->end(), id) + 1,
              "each server delimiter is exactly one special token, including "
              "beside literal client tags");
        }
        const auto client_only = QwenChatTemplate::RenderAndTokenize(
            *tokenizer, request.messages, options);
        Expect(client_only.has_value(), "client tag control encodes");
        for (const auto* tag : {"<tool_call>", "</tool_call>"})
          Expect(std::count(client_only->begin(), client_only->end(),
                            *tokenizer->FindSpecialToken(tag)) == 0,
                 "client-supplied delimiter spellings remain ordinary text");
        if (!literal_client_tags) {
          auto legacy = constrained->messages;
          legacy.front().content += legacy.front().framing_suffix;
          legacy.front().framing_suffix.clear();
          const auto rendered =
              QwenChatTemplate::Render(legacy, constrained->tools, options);
          TokenizerOptions framing;
          framing.parse_special_tokens = true;
          Expect(rendered &&
                     prepared.tokens == tokenizer->Encode(*rendered, framing),
                 "the full fallback prompt exactly matches main's legacy "
                 "instruction tokenization");
        }
      }
    }
  }
  // JSON-object prompts, schema prompts and their optional descriptions use
  // the same framing field. Native tools add no instruction or prompt work.
  for (const bool schema : {false, true}) {
    ChatRequest request(
        {{ChatRole::kSystem, "Client <tool_call>literal</tool_call>"},
         {ChatRole::kUser, "Return JSON."}});
    request.reasoning.enabled = false;
    request.response_format =
        schema
            ? superroc::sampling::JsonConstraint::Compile(
                  superroc::json::parse(
                      R"({"type":"object","properties":{"text":{"type":"string","const":"<tool_call>"}},"required":["text"],"additionalProperties":false})"),
                  true)
            : superroc::sampling::JsonConstraint::Object();
    request.response_format_description = "Describe <tool_call> in the schema.";
    superroc::sampling::SamplingConfig sampling;
    auto constrained =
        superroc::server::ConstrainChatRequest(request, runner, &sampling);
    Expect(constrained &&
               constrained->messages.front().content ==
                   request.messages.front().content &&
               constrained->messages.front().framing_suffix.find(
                   request.response_format_description + "\n\n" +
                   request.response_format->prompt()) != std::string::npos,
           "response formats and descriptions are separated from client "
           "message content");
    const auto tokens = QwenChatTemplate::RenderAndTokenize(
        *tokenizer, constrained->messages, options);
    // The description and the schema are client text: a tag spelled in them
    // stays characters, as in message content.
    Expect(
        tokens && std::count(tokens->begin(), tokens->end(),
                             *tokenizer->FindSpecialToken("<tool_call>")) == 0,
        "description/schema tags from the client stay text");
  }
  ChatRequest native({{ChatRole::kUser, "Call record."}});
  native.reasoning.enabled = false;
  native.tools = {
      {.name = "record",
       .parameters_json =
           R"({"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false})"}};
  superroc::sampling::SamplingConfig sampling;
  const auto constrained =
      superroc::server::ConstrainChatRequest(native, native_runner, &sampling);
  Expect(constrained && constrained->messages.front().framing_suffix.empty(),
         "native constraints add no instruction or change to the prompt");
  // Schemas native tags cannot enforce exactly, beside an ordinary neighbor,
  // under every tool choice: the request stays native as in llama.cpp, so the
  // prompt is the client's own and needs no extra prefill.
  for (
      const auto* schema :
      {R"({"type":"object","properties":{"text":{"type":"string","const":"\n</parameter>\n"}},"required":["text"],"additionalProperties":false})",
       R"({"type":"object","properties":{"text":{"type":"string"}},"patternProperties":{"^x_":{"type":"integer"}},"required":["text"]})",
       R"({"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","properties":{"text":{"type":"string"}},"required":["text"]})",
       R"({"type":"object","properties":{"date":{"type":"string","pattern":"^[0-9]{4}$"}}})",
       R"({"type":"object","properties":{"v":{"oneOf":[{"type":"string"},{"type":"integer"}]}}})",
       R"({"type":"object","properties":{"v":{"allOf":[{"type":"string"},{"minLength":1}]}}})",
       R"({"type":"object","properties":{"v":{"not":{"type":"null"}}}})",
       R"({"type":"object","properties":{"v":{"type":"string"}},"additionalProperties":true})",
       R"({"type":"object","properties":{"o":{"type":"object","properties":{"x":{"type":"integer"}}}}})"}) {
    for (const auto choice :
         {ChatRequest::ToolChoice::kAuto, ChatRequest::ToolChoice::kRequired}) {
      for (const bool strict : {false, true}) {
        ChatRequest request({{ChatRole::kSystem, "Be concise."},
                             {ChatRole::kUser, "Call record."}});
        request.reasoning.enabled = false;
        request.tool_choice = choice;
        const std::string definition =
            std::string(
                R"({"type":"function","function":{"name":"record","strict":)") +
            (strict ? "true" : "false") + R"(,"parameters":)" + schema + "}}";
        request.tools = {
            {.name = "bash",
             .parameters_json =
                 R"({"type":"object","properties":{"command":{"type":"string"}},"required":["command"]})"},
            {.name = "record",
             .parameters_json = schema,
             .definition_json = definition}};
        superroc::sampling::SamplingConfig sampled;
        std::optional<superroc::sampling::JsonConstraint::ToolFormat> format;
        std::optional<ChatRequest> result;
        try {
          result = superroc::server::ConstrainChatRequest(
              request, native_runner, &sampled, &format);
        } catch (const std::invalid_argument&) {
          // An impossible strict schema is rejected before generation.
          Expect(strict, "only strict schemas may be rejected");
          continue;
        }
        Expect(result &&
                   format ==
                       superroc::sampling::JsonConstraint::ToolFormat::kQwen &&
                   sampled.constraint,
               "a native runner keeps native calls for every schema");
        Expect(result->messages.front().framing_suffix.empty() &&
                   result->messages.front().content == "Be concise.",
               "a native runner adds no tool instruction to the prompt");
      }
    }
  }
}

}  // namespace

void TestLlamaRenderPrompt() {
  using superroc::tokenization::ChatRole;
  // Content plus framing_suffix (structured-output instructions) reach
  // the prompt when no tools are requested.
  ChatRequest plain({{ChatRole::kUser, "hi"}});
  plain.messages.front().framing_suffix = " [suffix]";
  const auto rendered = superroc::server::LlamaRenderPrompt(plain);
  Expect(rendered.has_value() && *rendered == "hi [suffix]",
         "llama render keeps content and framing_suffix");
  // SEC-FINAL-1: client ranges of the suffix are spans, the rest is not.
  plain.messages.front().framing_client_ranges = {{2, 6}};
  std::vector<superroc::core::TextSpan> spans;
  const auto with_spans = superroc::server::LlamaRenderPrompt(plain, &spans);
  Expect(with_spans.has_value() && spans.size() == 2 && spans[0].offset == 0 &&
             spans[0].size == 2 && spans[1].offset == 4 && spans[1].size == 6,
         "llama spans cover content and the suffix's client range");
  // Tool requests are refused, not silently dropped.
  for (const auto choice :
       {ChatRequest::ToolChoice::kAuto, ChatRequest::ToolChoice::kRequired}) {
    ChatRequest tools({{ChatRole::kUser, "hi"}});
    tools.tool_choice = choice;
    tools.tools = {{.name = "get_weather"}};
    Expect(!superroc::server::LlamaRenderPrompt(tools).has_value(),
           "llama render refuses tool requests");
  }
  // ToolChoice::kNone means the tools ride along unused, as in the Qwen
  // template path.
  ChatRequest none({{ChatRole::kUser, "hi"}});
  none.tool_choice = ChatRequest::ToolChoice::kNone;
  none.tools = {{.name = "get_weather"}};
  Expect(superroc::server::LlamaRenderPrompt(none).has_value(),
         "llama render ignores tools when choice is none");
}

void TestLlamaIncrementalTextNotExact() {
  // Llama TokenText pieces are not Decode()-exact (leading space),
  // other families are unaffected.
  Expect(!superroc::server::RunnerIncrementalTextIsExact(true),
         "llama incremental text is not exact");
  Expect(superroc::server::RunnerIncrementalTextIsExact(false),
         "non-llama incremental text stays exact");
}

// SUPERROC_CANONICAL_CACHE=1: a finished or cancelled request leaves only the
// state its prompt pass produced, so a follow-up restores the prompt
// checkpoint and reads the reply's tokens as prompt.
void TestCanonicalCacheKeepsOnlyPromptState() {
  Expect(superroc::server::SuperrocCanonicalCache(),
         "the switch is read from the environment");
  {
    auto stats = std::make_shared<FakeStats>();
    TextRunnerPool pool(std::make_shared<SnapshotRunner>(stats), 1);
    {
      auto root = pool.Acquire({1, 2, 3, 4});
      Expect(root.Prefill(4).decode_ready, "canonical root prefill");
      Expect(root.SelectNext().token == 90, "canonical root first token");
      root.Advance();
      Expect(root.SelectNext().token == 91, "canonical root second token");
      root.Advance();
      const auto commit = root.Commit();
      Expect(commit.snapshot_bytes == sizeof(FakeSnapshot),
             "the prompt checkpoint is still published");
    }
    auto continuation = pool.Acquire({1, 2, 3, 4, 90, 91, 7});
    Expect(continuation.cache_hit() &&
               continuation.cached_prompt_tokens() == 4 &&
               continuation.cache_restore_bytes() > 0,
           "the follow-up restores the prompt checkpoint, not the state "
           "after the reply");
    const auto suffix = continuation.Prefill(7);
    Expect(suffix.consumed_tokens == 3 && suffix.decode_ready,
           "the reply's tokens are read through the prompt path");
    continuation.Invalidate();
  }
  {
    auto stats = std::make_shared<FakeStats>();
    TextRunnerPool pool(std::make_shared<SnapshotRunner>(stats), 1);
    auto request = pool.Acquire({1, 2});
    request.Prefill(2);
    Expect(request.SelectNext().token == 90, "canonical cancel first token");
    request.Advance();
    request.Cancel();
    auto continuation = pool.Acquire({1, 2, 90, 7});
    Expect(continuation.cached_prompt_tokens() == 2 &&
               continuation.cache_restore_bytes() > 0,
           "a request cancelled while generating leaves the prompt "
           "checkpoint only");
    continuation.Invalidate();
  }
  {
    auto stats = std::make_shared<FakeStats>();
    TextRunnerPool pool(
        std::make_shared<PartialRetentionRunner>(stats, 64, 256, 1), 1);
    auto request =
        pool.Acquire({1, 2, 3, 4, 5, 6}, {}, [] { return false; }, {}, true, 5);
    const auto step = request.Prefill(4);
    Expect(step.consumed_tokens == 4 && !step.decode_ready,
           "canonical partial prefill");
    request.Cancel();
    auto continuation =
        pool.Acquire({1, 2, 3, 4, 5, 6, 7}, {}, {}, {}, true, 6);
    Expect(continuation.cached_prompt_tokens() == 4 &&
               continuation.cache_restore_bytes() == 0,
           "a cancelled prompt pass keeps its completed rows");
    continuation.Invalidate();
  }
}

// A runner whose prompt state depends on the cut points
// (canonical_min_pass_rows): with the canonical cache a prompt is cut and
// checkpointed only on multiples of 64 rows with that many rows on both
// sides. SUPERROC_TAIL_CAPTURE (192 in this process) moves the planned cut
// to (prompt - 16 - tail) rounded down to a 64-row multiple (the far
// checkpoint) when it stays past the reused frontier; without it the last
// allowed cut before the prompt end is planned. A cut inside the 256-row
// in-pass window is frozen inside the one pass that reaches the prompt end;
// a runner that refuses, or that window, keeps the pass end at the cut. The
// stable boundary and the complete prompt are not kept.
void TestCanonicalCacheCutsOnAllowedRows() {
  const auto steps = [](TextRunnerPool::Request& request) {
    std::vector<std::size_t> rows;
    while (!request.prefill_complete())
      rows.push_back(request.Prefill(2048).consumed_tokens);
    return rows;
  };
  auto runner = std::make_shared<ComponentInPassRunner>();
  runner->canonical_min_pass_rows = 16;
  TextRunnerPool pool(runner, 1);
  const std::vector<TextRunnerToken> prompt(1024, 1);
  {
    auto request = pool.Acquire(prompt, {}, {}, {}, true, 1016);
    Expect(steps(request) == std::vector<std::size_t>{1024},
           "one pass: the planned cut is frozen inside it");
    Expect(runner->pair_byte_queries == 0 && runner->pair_through_calls == 0,
           "no dual capture in canonical mode");
    // The far checkpoint: 1024 - 16 - 192 = 816, rounded down to a 64-row
    // multiple = 768 (256 rows before the prompt end, inside the runner's
    // in-pass window; today's point would be 960).
    Expect(runner->boundary_byte_queries == 1 &&
               runner->boundary_through_calls == 1 &&
               runner->boundary_positions == std::vector<std::size_t>{768},
           "the planned far cut is the one in-pass checkpoint");
    request.Commit();
  }
  {
    // The same prompt again, lookup off: the stored cut is not dropped from
    // the plan. The repeat runs the same pass through the boundary as the
    // first serve, so it computes the same state, and copies nothing.
    auto repeat = pool.Acquire(prompt, {}, {}, {}, false, 1016);
    Expect(steps(repeat) == std::vector<std::size_t>{1024} &&
               runner->boundary_through_calls == 2 &&
               runner->boundary_positions == std::vector<std::size_t>{768, 768},
           "a repeat runs the first serve's pass through the stored cut");
    repeat.Invalidate();
  }
  for (const std::size_t tokens : {std::size_t{1016}, std::size_t{1024}}) {
    auto again = pool.Acquire(
        std::vector<TextRunnerToken>(prompt.begin(), prompt.begin() + tokens),
        {}, {}, {}, true, tokens);
    Expect(again.cached_prompt_tokens() == 768,
           "only the cut is a checkpoint: not the stable boundary, not the "
           "complete prompt");
    again.Invalidate();
  }
  {
    // A follow-up that keeps the first prompt's rows except its last 40
    // (1024 - 40 = 984 shared rows) restores the far checkpoint 768.
    auto followup = pool.Acquire(std::vector<TextRunnerToken>(984, 1), {}, {},
                                 {}, true, 976);
    Expect(followup.cached_prompt_tokens() == 768,
           "a follow-up that changes only the closing rows restores the far "
           "checkpoint");
    followup.Invalidate();
  }
  {
    auto next = pool.Acquire(std::vector<TextRunnerToken>(1100, 1), {}, {}, {},
                             true, 1092);
    Expect(next.cached_prompt_tokens() == 768,
           "the follow-up restores the cut");
    // Its own far cut is 1100 - 16 - 192 = 892, rounded down to 832, which
    // trails the prompt end by 268 rows: outside the runner's 256-row
    // in-pass window, so the pass splits at the cut and the rest runs as
    // one pass (832 == 768 + 64, then 268).
    Expect(steps(next) == std::vector<std::size_t>{64, 268},
           "a far cut past the in-pass window splits its pass");
    next.Commit();
  }
  {
    // A runner that refuses the in-pass boundary keeps the split end.
    auto refusing = std::make_shared<ComponentInPassRunner>();
    refusing->canonical_min_pass_rows = 16;
    refusing->refuse_boundary = true;
    TextRunnerPool other(refusing, 1);
    auto request = other.Acquire(prompt, {}, {}, {}, true, 1016);
    Expect(steps(request) == std::vector<std::size_t>{768, 256},
           "a refused in-pass cut falls back to the split pass");
    Expect(refusing->boundary_byte_queries == 1 &&
               refusing->boundary_through_calls == 0,
           "the refusal never runs the in-pass step");
    request.Commit();
  }
  {
    // Step budgets cut too. 100 rows per step from row 832 (the far
    // checkpoint of the 1100-row prompt committed before): the steps end on
    // multiples of 64; this prompt's own far cut is 1300 - 16 - 192 = 1092,
    // rounded down to 1088, so the fourth step's pass ends on it and the
    // checkpoint publishes there; from 1088 the steps run 64 rows to 1216,
    // and the final 84 rows fit the budget as one pass.
    auto budgeted = pool.Acquire(std::vector<TextRunnerToken>(1300, 1), {}, {},
                                 {}, true, 1292);
    Expect(budgeted.cached_prompt_tokens() == 832, "budgeted restore");
    std::vector<std::size_t> rows;
    while (!budgeted.prefill_complete())
      rows.push_back(budgeted.Prefill(100).consumed_tokens);
    Expect(rows == std::vector<std::size_t>{64, 64, 64, 64, 64, 64, 84},
           "budgeted steps end on allowed rows, the pass on the far cut "
           "splits there");
    rows.clear();
    budgeted.Invalidate();
    auto tiny = pool.Acquire(std::vector<TextRunnerToken>(1100, 1), {}, {}, {},
                             true, 1092);
    while (!tiny.prefill_complete())
      rows.push_back(tiny.Prefill(5).consumed_tokens);
    // The far checkpoint published at 1088 is inside this 1100-row prompt:
    // 12 rows remain, below the 16-row rule, and no allowed cut lies before
    // the prompt end, so the budget is exceeded to it.
    Expect(rows == std::vector<std::size_t>{12},
           "a budget below the rule is exceeded up to the next allowed end");
    tiny.Invalidate();
  }
  {
    // A checkpoint shared with a waiting request lands on an allowed row
    // too: 500 common rows give a cut at 448.
    auto sharing = std::make_shared<ComponentInPassRunner>();
    sharing->canonical_min_pass_rows = 16;
    TextRunnerPool other(sharing, 1);
    auto request = other.Acquire(prompt, {}, {}, {}, true, 1016);
    Expect(request.ShareCheckpoint(500) == 448,
           "a shared checkpoint is moved back to an allowed row");
    Expect(request.ShareCheckpoint(10) == 0,
           "no allowed row before a short common prefix");
    Expect(steps(request) == std::vector<std::size_t>{448, 576},
           "the shared cut splits its pass, the planned cut is in-pass");
    Expect(sharing->boundary_through_calls == 1 &&
               sharing->boundary_positions == std::vector<std::size_t>{768},
           "the shared cut is not the in-pass view");
    request.Invalidate();
  }
  {
    // A prefill cancelled between two steps: a runner without a cut rule
    // keeps the completed rows as its live prefix, this one does not.
    auto retaining = std::make_shared<ComponentInPassRunner>();
    retaining->canonical_min_pass_rows = 16;
    retaining->partial_retention = true;
    TextRunnerPool other(retaining, 1);
    auto request =
        other.Acquire(prompt, {}, [] { return false; }, {}, true, 1016);
    Expect(request.Prefill(100).consumed_tokens == 64,
           "one budgeted step of a cancelled prefill");
    request.Cancel();
    auto again = other.Acquire(prompt, {}, {}, {}, true, 1016);
    Expect(again.cached_prompt_tokens() == 0,
           "a cancelled prompt pass leaves no live rows on a runner with a "
           "cut rule");
    again.Invalidate();
  }
  {
    // 11 more rows do not reach the next allowed cut beyond the far
    // checkpoint 1088 (published where the budgeted prefill's pass ended on
    // it): one pass, no new checkpoint.
    auto next = pool.Acquire(std::vector<TextRunnerToken>(1099, 1), {}, {}, {},
                             true, 1091);
    Expect(next.cached_prompt_tokens() == 1088,
           "the deepest allowed checkpoint is restored");
    Expect(steps(next) == std::vector<std::size_t>{11},
           "a short suffix is one pass");
    next.Invalidate();
  }
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--independent-cold") {
    if (::setenv("SUPERROC_COLD_NO_SNAPSHOTS", "1", 1) != 0 ||
        ::setenv("SUPERROC_TAIL_CAPTURE", "192", 1) != 0)
      return 2;
    if (::setenv("SUPERROC_COLD_SKIP_COPIES", "1", 1) != 0)
      return 2;
    TestIndependentColdText();
    TestColdCopiesWithFixedCuts();
    return 0;
  }
  if (argc == 2 && std::string_view(argv[1]) == "--canonical-cache") {
    // SUPERROC_CANONICAL_CACHE is read once, so arm it before the first
    // request in this process.
    if (::setenv("SUPERROC_CANONICAL_CACHE", "1", 1) != 0)
      return 2;
    // The late checkpoint is asked for as well: without the cut rule this
    // makes the component runner capture inside its pass.
    if (::setenv("SUPERROC_TAIL_CAPTURE", "192", 1) != 0)
      return 2;
    TestCanonicalCacheKeepsOnlyPromptState();
    TestCanonicalCacheCutsOnAllowedRows();
    return 0;
  }
  if (argc == 2 && std::string_view(argv[1]) == "--tail-capture") {
    // Dual in-pass capture: SUPERROC_TAIL_CAPTURE is read
    // once, so arm it before the first request in this process. This mode
    // runs the pair plumbing alone; the default invocation (env unset)
    // asserts the pair is never queried.
    if (::setenv("SUPERROC_TAIL_CAPTURE", "192", 1) != 0)
      return 2;
    TestInPassPairPlumbing();
    TestGridCheckpointsRideInsideThePass();
    return 0;
  }
  TestLlamaRenderPrompt();
  TestLlamaIncrementalTextNotExact();
  TestRawPromptBosRule();
  TestPromptCountingValidatesCapabilitiesBeforeInference();
  TestFlintToolGrammarStartsInTheAutoPhase();
  TestServerInstructionsAreFraming();
  TestUnconstrainedNativeToolsSkipTheGrammar();
  TestPreparedConstraintVocabularyKeepsGrammarBehavior();
  // The cache warning assertion in this binary matches the plain "[WARN]
  // [cache]" text captured from a redirected sink; a TTY stderr tints it.
  ::setenv("NO_COLOR", "1", 1);
  TestInPassStableCheckpoint();
  TestInPassRefusalKeepsThePassShape();
  TestInPassFailureRetainsOnlyCompletedCheckpoints();
  TestInPassPairPlumbing();
  TestGridCheckpointsRideInsideThePass();
  TestNewImageGetsAStableCheckpoint();
  TestGeneratedFrontierForksBeforeMutation();
  TestGeneratedFrontierPersistsForForks();
  TestCancellationRetainsOnlyCompletedWork();
  TestCancelledPrefillRetainsCompletedChunks();
  TestPromptReuseCanBeDisabledPerRequest();
  TestStableChatPrefixSurvivesInterruptedFraming();
  TestWarmChatCheckpointsStopAtTheStableBoundary();
  TestWarmHitAdvancesTheStableCheckpoint();
  TestHistoryEditsRestoreIntermediateCheckpoints();
  TestDeterministicCutsIgnoreSharedPrefixes();
  TestDeterministicCutsIgnoreDiskSharedPrefixes();
  TestChatFallbackSurvivesSnapshotBudgetPressure();
  TestFullChatCheckpointRestoresWithoutSuffixPrefill();
  TestDiskOnlyCaptureReservesBudgetBeforeCommit();
  TestDiskPreflightAvoidsUnusableCapture();
  TestBoundedPrefillDecodeAndPrefixReuse();
  TestAbandonedRequestRollsBackState();
  TestRequestBindsAndClearsCancellation();
  TestBatchedAdvancePreservesIndependentRequests();
  TestResourceClaimsAreValidatedBeforeAllocation();
  TestSnapshotForkAndUnsupportedCapabilities();
  TestSnapshotCacheBranchesOnePrefixIntoIndependentStates();
  std::ostringstream normal_log;
  auto* previous = std::clog.rdbuf(normal_log.rdbuf());
  TestSnapshotRetentionUsesPromptBoundary();
  std::clog.rdbuf(previous);
  Expect(normal_log.str().find("action=removed") == std::string::npos &&
             normal_log.str().find("action=skipped") == std::string::npos,
         "routine cache replacement stays quiet");

  std::ostringstream eviction_log;
  previous = std::clog.rdbuf(eviction_log.rdbuf());
  TestEntryCapacityEvictionIsLogged();
  std::clog.rdbuf(previous);
  Expect(
      eviction_log.str().find("action=removed") != std::string::npos &&
          eviction_log.str().find("reason=entry_capacity") != std::string::npos,
      "evicting a retained prefix for entry capacity is reported");

  TestSnapshotCacheCapacityIsReportedAtStartup();
  TestMeminfoAvailableExcludesFreeCma();
  TestCgroupAvailableCountsReclaimableCache();
  TestSnapshotStartupReportsSelectedLimits();
  TestPersistentSnapshotRestoresAcrossPools();
  TestSharedPrefixIsLearnedAndRestoredAcrossConversations();
  TestRamLearnsDivergenceBoundaries();
  TestLearnedBoundarySurvivesExactRepublication();
  TestCoincidentCacheBoundariesShareOneCopy();
  TestMeasuredStateIsReconciledWithClaim();
  TestSnapshotBudgetRefusalDoesNotFailCompletedRequest();
  std::ostringstream failure_log;
  previous = std::clog.rdbuf(failure_log.rdbuf());
  TestSnapshotCaptureFailureReleasesReservationAndKeepsRequestSuccessful();
  std::clog.rdbuf(previous);
  Expect(
      failure_log.str().find("[WARN] [cache]") != std::string::npos &&
          failure_log.str().find("reason=capture_failure") != std::string::npos,
      "cache fallback retains an actionable warning");
  std::cout << "All text model runner tests passed\n";
  return 0;
}

namespace {

void TestSnapshotRoomMath() {
  using superroc::server::MeminfoTotalBytes;
  using superroc::server::ResolveSnapshotFloorBytes;
  using superroc::server::SnapshotRoomBytesFromMeminfo;
  constexpr std::int64_t kib = 1024;
  Expect(MeminfoTotalBytes("MemTotal:       8000000 kB\n") == 8000000 * kib,
         "MemTotal parses to bytes");
  Expect(!MeminfoTotalBytes("MemAvailable:  8000000 kB\n"),
         "missing MemTotal keeps the caller's fallback");
  Expect(
      SnapshotRoomBytesFromMeminfo("MemAvailable:  100 kB\n", 0) == 100 * kib,
      "room without a floor is MemAvailable");
  Expect(SnapshotRoomBytesFromMeminfo(
             "MemAvailable:  100 kB\nCmaFree:  10 kB\n", 50 * 1024) == 40 * kib,
         "room subtracts CMA pages and the floor");
  Expect(SnapshotRoomBytesFromMeminfo("MemAvailable:  100 kB\n", 200 * 1024) ==
             -100 * kib,
         "room goes negative under the floor");
  Expect(!SnapshotRoomBytesFromMeminfo("MemTotal:  8000000 kB\n", 0),
         "missing MemAvailable keeps main's behaviour");
  Expect(!ResolveSnapshotFloorBytes(0), "floor 0 is off");
  Expect(ResolveSnapshotFloorBytes(123) == 123, "explicit floors pass through");
}

void TestSnapshotFloorFlagOptions() {
  {
    auto stats = std::make_shared<FakeStats>();
    auto runner = std::make_shared<SnapshotRunner>(stats);
    std::ostringstream startup_log;
    auto* previous = std::clog.rdbuf(startup_log.rdbuf());
    {
      TextRunnerPool pool(runner, 1, std::nullopt,
                          {.capacity_bytes = 0, .floor_bytes = 1 << 30});
    }
    std::clog.rdbuf(previous);
    Expect(
        startup_log.str().find(" floor_bytes=1073741824 ") != std::string::npos,
        "a normal floor value reaches the load line");
    Expect(
        startup_log.str().find(" basis=system_memory\n") != std::string::npos,
        "the load line names the system-memory basis");
  }
  if (superroc::server::DefaultSnapshotFloorBytes().has_value()) {
    auto stats = std::make_shared<FakeStats>();
    auto runner = std::make_shared<SnapshotRunner>(stats);
    bool refused = false;
    try {
      TextRunnerPool pool(
          runner, 1, std::nullopt,
          {.capacity_bytes = 0, .floor_bytes = std::size_t{1} << 60});
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    Expect(refused, "a floor above MemTotal is refused at startup");
    Expect(stats->states_created == 0, "refusal precedes state allocation");
  }
}

void TestFloorRefusesDiskCaptureWithoutRamReserve() {
  // A refused RAM reserve can still leave a disk capture
  // reserved; the floor refuses that device copy too. No Snapshot call
  // without the check directly before it.
  std::ifstream meminfo("/proc/meminfo");
  std::ostringstream text;
  text << meminfo.rdbuf();
  const auto available = superroc::server::MeminfoAvailableBytes(text.str());
  constexpr std::size_t kSnapshot = std::size_t{16} << 20;
  constexpr std::size_t kRoom = std::size_t{8} << 20;
  if (!available.has_value() || *available <= kRoom + kSnapshot)
    return;  // Needs a Linux host with headroom; the boxes qualify.
  class OversizedSnapshotRunner final : public PersistentSnapshotRunner {
  public:
    using PersistentSnapshotRunner::PersistentSnapshotRunner;
    [[nodiscard]] std::size_t SnapshotPayloadBytes(
        const TextRunnerState&) const override {
      return std::size_t{16} << 20;
    }
  };
  TemporaryDirectory directory;
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<OversizedSnapshotRunner>(
      stats, "artifact-floor", /*retained_snapshot_capacity_bytes=*/
      std::size_t{8} << 30);
  runner->retained_snapshot_ceiling_bytes = std::size_t{8} << 30;
  // Room ≈ +8 MiB: robustly positive, robustly under the 16 MiB snapshot.
  const std::size_t floor = *available - kRoom;
  TextRunnerPool pool(runner, 1,
                      TextRunnerDiskCacheOptions{
                          .directory = directory.path(),
                          .capacity_bytes = std::size_t{8} << 30,
                          .staging_capacity_bytes = std::size_t{4} << 30,
                          .min_checkpoint_step_tokens = 0,
                      },
                      {.capacity_bytes = 0, .floor_bytes = floor});
  auto request = pool.Acquire({1, 2, 3});
  Expect(static_cast<bool>(request), "request acquires under the floor");
  (void)request.Prefill(3);
  request.CapturePromptSnapshot();
  Expect(stats->snapshot_captures == 0,
         "a refused RAM reserve leaves no device copy for disk either");
  const auto commit = request.Commit();
  Expect(commit.disk_queued_bytes == 0, "nothing is queued for disk");
}

void TestFloorOffMatchesMainNumbers() {
  // With the floor off the capacity callable takes main's
  // numbers (cgroup included), not the 32 GiB static cap. Claims above any
  // test host's headroom, so the host binds deterministically: every Strix
  // A Strix Halo machine has 128 GiB total, hence a ceiling below 128 GiB.
  if (superroc::server::HostSnapshotCeilingBytes() >= (std::size_t{128} << 30))
    return;
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<SnapshotRunner>(
      stats, 64, 256,
      /*retained_snapshot_capacity_bytes=*/std::size_t{256} << 30);
  runner->retained_snapshot_ceiling_bytes = std::size_t{128} << 30;
  std::ostringstream startup_log;
  auto* previous = std::clog.rdbuf(startup_log.rdbuf());
  {
    TextRunnerPool pool(
        runner, 1, std::nullopt,
        {.capacity_bytes = std::size_t{256} << 30, .floor_bytes = 0});
  }
  std::clog.rdbuf(previous);
  const auto output = startup_log.str();
  const auto event = output.find("event=snapshot_cache_configured ");
  Expect(event != std::string::npos, "startup reports snapshot limits");
  const auto line = output.substr(event, output.find('\n', event) - event);
  const auto field = [&](std::string_view name) {
    const auto start = line.find(name);
    Expect(start != std::string::npos, "startup reports the requested field");
    std::istringstream value(line.substr(start + name.size()));
    std::size_t bytes = 0;
    Expect(static_cast<bool>(value >> bytes), "startup byte field is numeric");
    return bytes;
  };
  Expect(line.find(" basis=static") != std::string::npos,
         "floor off reports the static basis");
  Expect(field("capacity_bytes=") < (std::size_t{128} << 30),
         "floor off binds the explicit limit by host headroom, as on main");
  Expect(field("max_bytes=") < (std::size_t{128} << 30),
         "floor off reports main's ceiling");
}

void TestFloorBindingAtLoadWarns() {
  // Floor active and no room at load → one WARN line.
  std::ifstream meminfo("/proc/meminfo");
  std::ostringstream text;
  text << meminfo.rdbuf();
  const auto total = superroc::server::MeminfoTotalBytes(text.str());
  if (!total.has_value() || *total == 0)
    return;  // Needs readable MemTotal; the boxes qualify.
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<SnapshotRunner>(stats);
  std::ostringstream startup_log;
  auto* previous = std::clog.rdbuf(startup_log.rdbuf());
  {
    // A floor of exactly MemTotal is allowed (only above is refused) and
    // leaves no room on any host: available < total, always.
    TextRunnerPool pool(
        runner, 1, std::nullopt,
        {.capacity_bytes = 0, .floor_bytes = static_cast<std::size_t>(*total)});
  }
  std::clog.rdbuf(previous);
  const auto output = startup_log.str();
  Expect(output.find("event=snapshot_cache_configured ") != std::string::npos,
         "the configured line still reports");
  const auto warn = output.find("event=snapshot_cache_floor_binds_at_load ");
  Expect(warn != std::string::npos, "a binding floor warns once at load");
  const auto warn_line = output.substr(warn, output.find('\n', warn) - warn);
  Expect(warn_line.find("floor_bytes=" + std::to_string(*total)) !=
             std::string::npos,
         "the warning names the floor");
  Expect(warn_line.find("available_bytes=") != std::string::npos,
         "the warning names the available memory");
  Expect(output.find("event=snapshot_cache_floor_binds_at_load ", warn + 1) ==
             std::string::npos,
         "the warning fires once");
}

void TestSnapshotFloorNotApplicableToSharedRows() {
  // A runner whose copies share session rows keeps main's
  // static budget whatever --cache-floor-bytes says. An explicit floor
  // only notes that once; the server starts normally, even above MemTotal.
  class SharedRowsRunner final : public SnapshotRunner {
  public:
    using SnapshotRunner::SnapshotRunner;
    [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
      auto descriptor = SnapshotRunner::Descriptor();
      descriptor.capabilities.snapshot_device_copies = false;
      return descriptor;
    }
  };
  // Claims above any test host's headroom, so the host binds
  // deterministically (same shape as TestFloorOffMatchesMainNumbers).
  if (superroc::server::HostSnapshotCeilingBytes() >= (std::size_t{128} << 30))
    return;
  const auto start_with_floor = [](std::size_t floor_bytes) {
    auto stats = std::make_shared<FakeStats>();
    auto runner = std::make_shared<SharedRowsRunner>(
        stats, 64, 256,
        /*retained_snapshot_capacity_bytes=*/std::size_t{256} << 30);
    runner->retained_snapshot_ceiling_bytes = std::size_t{128} << 30;
    std::ostringstream startup_log;
    auto* previous = std::clog.rdbuf(startup_log.rdbuf());
    {
      TextRunnerPool pool(runner, 1, std::nullopt,
                          {.capacity_bytes = std::size_t{256} << 30,
                           .floor_bytes = floor_bytes});
    }
    std::clog.rdbuf(previous);
    return startup_log.str();
  };
  const auto output = start_with_floor(1 << 30);
  const auto event = output.find("event=snapshot_cache_configured ");
  Expect(event != std::string::npos, "startup reports snapshot limits");
  const auto line = output.substr(event, output.find('\n', event) - event);
  Expect(line.find(" basis=static") != std::string::npos,
         "shared rows report the static basis with an explicit floor");
  Expect(output.find("event=snapshot_cache_floor_not_applicable "
                     "reason=shared_session_rows") != std::string::npos,
         "an explicit floor on shared rows notes why once");
  const auto field = [&](std::string_view name) {
    const auto start = line.find(name);
    Expect(start != std::string::npos, "startup reports the requested field");
    std::istringstream value(line.substr(start + name.size()));
    std::size_t bytes = 0;
    Expect(static_cast<bool>(value >> bytes), "startup byte field is numeric");
    return bytes;
  };
  Expect(field("capacity_bytes=") < (std::size_t{128} << 30),
         "shared rows bind the explicit limit by host headroom, as on main");
  Expect(field("max_bytes=") < (std::size_t{128} << 30),
         "shared rows report main's ceiling");
  // Above MemTotal the server still starts: the floor does not apply.
  bool started = false;
  try {
    (void)start_with_floor(std::size_t{1} << 60);
    started = true;
  } catch (const std::invalid_argument&) {
  }
  Expect(started, "an inapplicable floor is not refused at startup");
  // Negative room, zero floor events: with MemTotal as the floor the room
  // is always negative, and nothing may shrink, skip, refuse or warn.
  std::ifstream meminfo("/proc/meminfo");
  std::ostringstream text;
  text << meminfo.rdbuf();
  const auto total = superroc::server::MeminfoTotalBytes(text.str());
  if (!total.has_value() || *total == 0)
    return;  // Needs readable MemTotal; the boxes qualify.
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<SharedRowsRunner>(stats);
  std::ostringstream log;
  auto* previous = std::clog.rdbuf(log.rdbuf());
  {
    TextRunnerPool pool(
        runner, 1, std::nullopt,
        {.capacity_bytes = 0, .floor_bytes = static_cast<std::size_t>(*total)});
    auto request = pool.Acquire({1, 2, 3});
    Expect(static_cast<bool>(request), "request acquires with no floor");
    (void)request.Prefill(3);
    request.CapturePromptSnapshot();
    Expect(stats->snapshot_captures == 1,
           "the copy is captured: negative room refuses nothing");
  }
  std::clog.rdbuf(previous);
  Expect(log.str().find("host_floor") == std::string::npos,
         "no shrink, skip or refusal without device copies");
  Expect(log.str().find("event=snapshot_cache_floor_binds_at_load ") ==
             std::string::npos,
         "no binding warning without a resolved floor");
}

}  // namespace
