#include "src/cli/serve/text_model_runner.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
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
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/cli/serve/component_text_cache.hpp"
#include "src/cli/serve/continuation_disk_store.hpp"
#include "src/cli/serve/gemma4_snapshot_size.hpp"
#include "src/cli/serve/glimmer_thought_end.hpp"
#include "src/cli/serve/longer_prefix_price.hpp"
#include "src/cli/serve/reasoning_tags.hpp"
#include "src/core/json.hpp"
#include "src/core/reasoning_fields.hpp"
#include "src/models/flint/flint_chat.hpp"
#include "src/models/ling3/snapshot_size.hpp"
#include "src/models/qwen/control_tokens.hpp"
#include "src/models/qwen/vision/prompt.hpp"
#include "src/models/raon1/snapshot_size.hpp"
#include "tests/cache/fake_adapter.hpp"

using superroc::tokenization::kImEnd;
using superroc::tokenization::kImStart;

namespace {

namespace cc = superroc::cache;
namespace ct = superroc::cache::testing;

using superroc::server::ChatRequest;
using superroc::server::ComponentCacheResources;
using superroc::server::ComponentCaptureBuffer;
using superroc::server::PromptPassRows;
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
  ReasoningTags ReasoningBudgetTags() const override {
    return {"<think>", "</think>", {"</think>"}};
  }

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
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeText(
      std::string_view text) const override {
    return FakeRunner::Tokenize(text);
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
  // A family that prepares its prompts itself: its text is counted as it is
  // rendered, and its pictures as they are prepared.
  class PicturePrompts final : public FakeRunner {
  public:
    using FakeRunner::FakeRunner;
    [[nodiscard]] std::optional<superroc::server::TextPreparedPrompt>
    PreparePrompt(const ChatRequest& request) const override {
      ++prepared;
      auto tokens = RenderAndTokenize(request);
      if (!tokens)
        return std::nullopt;
      for (const auto& message : request.messages)
        tokens->insert(tokens->end(), 4 * message.images.size(), 7);
      return superroc::server::TextPreparedPrompt{std::move(*tokens), {}, 0};
    }
    mutable int prepared{0};
  };
  const PicturePrompts pictures(stats);
  auto& input = request.messages.front();
  input.content = "What is this?";
  Expect(pictures.CountPromptTokens(request) == input.content.size() + 4,
         "the tokens of a picture count");
  input.images.clear();
  Expect(pictures.CountPromptTokens(request) == input.content.size() &&
             pictures.prepared == 1,
         "text is counted without preparing a prompt");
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

class FakeSnapshot : public TextRunnerSnapshot {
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

template<typename Base>
class InPassRunnerOver final : public Base {
public:
  using Base::Base;
  bool to_disk{false};
  bool fail_after_prefill{false};
  /// No memory for the copy: the pass runs, and hands none over.
  bool copy_fails{false};
  std::size_t widest{64};
  std::size_t min_rows{0};
  mutable std::size_t through_calls{0};
  TextRunnerDescriptor Descriptor() const override {
    auto descriptor = Base::Descriptor();
    descriptor.capabilities.in_pass_checkpoint = true;
    descriptor.capabilities.in_pass_checkpoint_disk = to_disk;
    descriptor.capabilities.prompt_min_pass_rows = min_rows;
    return descriptor;
  }
  std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState&, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::size_t boundary) const override {
    if (boundary <= offset ||
        boundary >= std::min(prompt.size(), offset + std::min(budget, widest)))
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
    if (checkpoint != nullptr && !copy_fails) {
      ++this->stats_->snapshot_captures;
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
using InPassRunner = InPassRunnerOver<SnapshotRunner>;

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
  ReasoningTags ReasoningBudgetTags() const override {
    return {"<think>", "</think>", {"</think>"}};
  }

  mutable ct::FakeAdapter* adapter{};
  bool no_backing = false;
  mutable std::size_t backing_requests = 0;
  mutable std::size_t last_backing_budget = 0;
  std::size_t component_ceiling = 64ULL << 20;
  bool refuse_pair{false};
  bool refuse_boundary{false};
  bool in_pass_grid{false};
  /// Rows the fake cannot freeze: off this alignment, or past this count.
  std::size_t grid_alignment{128};
  std::size_t grid_limit{4};
  std::size_t pass_rows{16384};
  /// Keep a copy inside a pass only when that pass ends the prompt.
  bool reach_prompt_end{false};
  /// Two-row blocks in the fake's pool: 4096 rows unless a test needs more.
  std::size_t row_blocks{2048};
  /// Saved private states the fake's pool holds.
  std::size_t private_blocks{128};
  mutable std::size_t prefill_calls{0};
  struct GridPass {
    std::size_t first, last;
    std::vector<std::size_t> views;
    std::size_t late, stable;
  };
  mutable std::vector<GridPass> grid_passes;
  std::size_t canonical_min_pass_rows{0};
  std::size_t prompt_min_pass_rows{0};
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
    return {.model_id = "component-in-pass-fake",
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
                             .canonical_min_pass_rows = canonical_min_pass_rows,
                             .prompt_min_pass_rows = prompt_min_pass_rows},
            .persistence = std::nullopt};
  }
  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    return {.resident_weights_bytes = std::nullopt,
            .state_capacity_bytes = 1ULL << 30,
            .per_request_state_bytes = 256,
            .temporary_scratch_bytes = 0,
            .retained_snapshot_capacity_bytes = 16ULL << 20,
            .retained_snapshot_ceiling_bytes = component_ceiling,
            .requires_device_runtime_lock = false};
  }
  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }
  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view) const override {
    return {1};
  }
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeText(
      std::string_view text) const override {
    return Tokenize(text);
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
    if (no_backing) {
      resources->commit_backing = [this](std::size_t bytes) {
        ++backing_requests;
        last_backing_budget = bytes;
        throw superroc::server::ComponentBackingTooSmall();
      };
      resources->prepare_prefill = [](std::size_t) {
        throw std::logic_error("unexpected prepare without backing");
      };
    }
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
    const auto count = PromptPassRows(prompt.size() - offset, budget, pass_rows,
                                      prompt_min_pass_rows);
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
    const auto end =
        offset + std::min({budget, prompt.size() - offset, pass_rows});
    return boundary > offset && boundary < end && end - boundary <= 8 &&
                   (!reach_prompt_end || end == prompt.size())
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
    const auto count = std::min({budget, prompt.size() - offset, pass_rows});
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

void TestComponentBudgetPressure() {
  auto runner = std::make_shared<ComponentInPassRunner>();
  runner->component_ceiling = 0;
  bool refused = false;
  try {
    TextRunnerPool pool(runner, 1);
  } catch (const std::runtime_error& e) {
    refused = std::string_view(e.what()).find("initial RAM budget 0 bytes") !=
              std::string_view::npos;
  }
  Expect(refused, "zero component ceiling must fail with a useful error");
  runner->component_ceiling = 4ULL << 20;
  runner->no_backing = true;
  bool explicit_refused = false;
  try {
    TextRunnerPool fixed(runner, 1, std::nullopt,
                         {.capacity_bytes = 4ULL << 20});
  } catch (const superroc::server::ComponentBackingTooSmall&) {
    explicit_refused = true;
  }
  Expect(explicit_refused, "must preserve explicit backing requirement");
  // The post-slot claim already reflects session allocations. Tighten it
  // once for the pool, without charging each slot against it a second time.
  runner = std::make_shared<ComponentInPassRunner>();
  runner->component_ceiling = 4ULL << 20;
  runner->no_backing = true;
  TextRunnerPool pool(runner, 8);
  Expect(pool.capacity() == 8 && runner->backing_requests == 1 &&
             runner->last_backing_budget == runner->component_ceiling,
         "the shared snapshot allowance must be applied once per pool");
  for (int round = 0; round < 2; ++round) {
    std::vector<TextRunnerPool::Request> requests;
    for (int i = 1; i <= 8; ++i) {
      requests.push_back(pool.Acquire(std::vector<TextRunnerToken>(1024, i), {},
                                      {}, {}, true, 1016));
    }
    for (auto& cold : requests) {
      Expect(!cold.cached_prompt_tokens(), "unexpected reuse without backing");
      while (!cold.prefill_complete())
        (void)cold.Prefill(2048);
      const auto metrics = cold.Commit();
      Expect(!metrics.snapshot_bytes, "snapshot published without backing");
    }
  }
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

// A server that has run for a while holds as many saved conversations as it
// may, each the last of its own. A long prompt that lets a short question pass
// still gets a place among them.
void TestPausedPromptBesideAFullCache() {
  auto runner = std::make_shared<ComponentInPassRunner>();
  runner->row_blocks = 1U << 15;
  runner->private_blocks = 1024;
  TextRunnerPool pool(runner, 1);
  for (int i = 0; i != 200; ++i) {
    std::vector<TextRunnerToken> prompt(24, 1000 + i);
    auto other = pool.Acquire(prompt, {}, {}, {}, true, 16);
    while (!other.prefill_complete())
      (void)other.Prefill(2048);
    other.Commit();
  }
  auto paused = pool.Acquire(std::vector<TextRunnerToken>(6000, 7), {}, {}, {},
                             true, 5990);
  const auto position = paused.Prefill(2048).consumed_tokens;
  Expect(position != 0 && !paused.prefill_complete(), "one pass of a long one");
  const auto aside = paused.TakeAside(position);
  Expect(aside.has_value() && aside->position == position &&
             aside->prompt.size() == 6000,
         "a full cache has no place for the paused prompt");
  auto resumed = pool.Acquire(aside->prompt, {}, {}, {}, true, 5990);
  Expect(resumed.cached_prompt_tokens() == position,
         "the paused prompt does not go on from its place");
  resumed.Invalidate();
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

void TestLightPromptSnapshot() {
  class BoundSnapshot final : public FakeSnapshot {
  public:
    explicit BoundSnapshot(const FakeState& state)
        : FakeSnapshot(state.position, state.decode_count, state.frontier),
          owner(&state) {}
    bool BoundToState() const noexcept override { return true; }
    bool PrefersState(const superroc::server::ContinuationState& state)
        const noexcept override {
      return owner == &state;
    }
    std::size_t PayloadBytes() const noexcept override { return sizeof(*this); }
    const FakeState* owner;
  };
  class LightRunner final : public SnapshotRunner {
  public:
    using SnapshotRunner::SnapshotRunner;
    std::size_t SnapshotPayloadBytes(const TextRunnerState&) const override {
      ++stats_->snapshot_size_queries;
      return sizeof(BoundSnapshot) + sizeof(TextRunnerToken);
    }
    std::optional<std::size_t> LightSnapshotBytes(
        const TextRunnerState&) const override {
      return sizeof(BoundSnapshot);
    }
    std::unique_ptr<TextRunnerSnapshot> LightSnapshot(
        const TextRunnerState& state) const override {
      return std::make_unique<BoundSnapshot>(RequireFakeState(state));
    }
  };
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<LightRunner>(stats);
  TextRunnerPool pool(runner, 1, std::nullopt,
                      {.capacity_bytes = sizeof(BoundSnapshot)});
  auto root = pool.Acquire({1, 2, 3, 4});
  Expect(root.Prefill(4).decode_ready, "prompt reaches its boundary");
  Expect(root.SelectNext().token == 90, "first reply starts with reasoning");
  root.Advance();
  Expect(root.SelectNext().token == 91, "first reply has a visible answer");
  root.Advance();
  const auto commit = root.Commit();
  Expect(stats->snapshot_size_queries > 0 && stats->snapshot_captures == 0 &&
             commit.snapshot_bytes == sizeof(BoundSnapshot) &&
             commit.disk_queued_bytes == 0,
         "only the light prompt copy fits");
  auto next = pool.Acquire({1, 2, 3, 4, 91, 7});
  Expect(next.cache_hit() && next.cached_prompt_tokens() == 4 &&
             next.cache_restore_bytes() == sizeof(BoundSnapshot) &&
             stats->snapshot_restores == 1,
         "omitting reasoning restores the whole prompt");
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

// A runner that says so saves the copy taken inside the pass to disk as well,
// with or without room for it in memory. The others are cut at the boundary.
void TestInPassCheckpointReachesTheDisk() {
  using Runner = InPassRunnerOver<PersistentSnapshotRunner>;
  for (const bool to_disk : {true, false}) {
    for (const bool room : {true, false}) {
      const std::string what = std::string(to_disk ? "in-pass" : "cut") +
                               (room ? ", kept in memory" : ", disk only");
      TemporaryDirectory directory;
      const TextRunnerDiskCacheOptions disk_cache{
          .directory = directory.path(),
          .capacity_bytes = 4096,
          .staging_capacity_bytes = 4096,
      };
      auto stats = std::make_shared<FakeStats>();
      {
        auto runner = std::make_shared<Runner>(
            stats, "artifact-A", room ? 256 : sizeof(FakeSnapshot) - 1);
        runner->to_disk = to_disk;
        TextRunnerPool pool(runner, 1, disk_cache);
        auto request = pool.Acquire({1, 2, 3, 40, 41}, {}, {}, {}, true, 3);
        while (!request.prefill_complete())
          (void)request.Prefill(64);
        const auto commit = request.Commit();
        Expect(
            commit.disk_queued_bytes > 0 && (commit.snapshot_bytes > 0) == room,
            what + ": the copy goes where there is room");
        Expect(
            stats->prefill_spans == (to_disk ? std::vector<std::size_t>{5}
                                             : std::vector<std::size_t>{3, 2}),
            what + ": only a cut ends the pass");
      }
      auto reader = std::make_shared<Runner>(stats, "artifact-A");
      TextRunnerPool restarted(reader, 1, disk_cache);
      auto next =
          restarted.Acquire({1, 2, 3, 50, 51, 7, 40}, {}, {}, {}, true, 6);
      Expect(next.cache_disk_hit() && next.cached_prompt_tokens() == 3,
             what + ": the next turn finds the boundary on disk");
      next.Invalidate();
    }
  }
}

// A copy that fails inside the pass costs the conversation its saved start,
// not the reply: the pass ends with the first token, and the room reserved for
// the copy is free for the next one, in the cache and for the disk.
void TestAFailedInPassCopyKeepsTheReply() {
  for (const bool room : {true, false}) {
    TemporaryDirectory directory;
    auto stats = std::make_shared<FakeStats>();
    auto runner = std::make_shared<InPassRunnerOver<PersistentSnapshotRunner>>(
        stats, "artifact-A", room ? 256 : sizeof(FakeSnapshot) - 1);
    runner->to_disk = true;
    runner->copy_fails = true;
    TextRunnerPool pool(runner, 1,
                        TextRunnerDiskCacheOptions{
                            .directory = directory.path(),
                            .capacity_bytes = 4096,
                            // One file of about 250 bytes at a time.
                            .staging_capacity_bytes = 300,
                            .min_checkpoint_step_tokens = 0,
                        });
    auto request = pool.Acquire({1, 2, 3, 40, 41}, {}, {}, {}, true, 3);
    const auto step = request.Prefill(64);
    Expect(step.consumed_tokens == 5 && step.decode_ready &&
               stats->snapshot_captures == 0,
           "the pass ends the prompt without the copy");
    request.CapturePromptSnapshot();
    const auto commit = request.Commit();
    Expect(stats->snapshot_captures == 1 && commit.disk_queued_bytes > 0,
           "the copy at the prompt end finds the room the failed one had");
  }
}

// A runner without component cache that holds every row of a finished pass.
template<typename Base>
class StandingRunner final : public Base {
public:
  using Base::Base;
  bool stands{true};
  /// Rows a pass may hold, and how many saved rows it can stop at.
  std::size_t pass_rows{512};
  std::size_t view_limit{64};
  /// Rows by which the first pass ends before what was claimed for it.
  std::size_t first_pass_short{0};
  /// The first pass has no room to keep rows: it ends at the first of them.
  bool first_pass_without_room{false};
  bool fixed_cuts{false};
  mutable std::vector<std::vector<std::size_t>> views;

  [[nodiscard]] std::size_t PromptCheckpointInterval() const override {
    return 100;
  }
  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    auto descriptor = Base::Descriptor();
    descriptor.max_context = 1024;
    descriptor.capabilities.in_pass_grid = stands;
    descriptor.capabilities.deterministic_prefill_cuts = fixed_cuts;
    return descriptor;
  }
  [[nodiscard]] TextPrefillStep Prefill(TextRunnerState& state,
                                        std::span<const TextRunnerToken> prompt,
                                        std::size_t offset,
                                        std::size_t budget) const override {
    return Base::Prefill(state, prompt, offset, std::min(budget, pass_rows));
  }
  [[nodiscard]] TextModelRunner::PrefillGridClaim PrefillCheckpointGrid(
      const TextRunnerState&, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::span<const std::size_t> points) const override {
    TextModelRunner::PrefillGridClaim claim{
        .rows = std::min({budget, pass_rows, prompt.size() - offset})};
    while (claim.views < std::min(points.size(), view_limit) &&
           points[claim.views] < offset + claim.rows)
      ++claim.views;
    return claim;
  }
  [[nodiscard]] TextPrefillStep PrefillThroughGrid(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget, std::span<const std::size_t> grid,
      std::size_t boundary_first, std::size_t boundary,
      const std::function<void(std::size_t)>& capture) const override {
    Expect(boundary_first == 0 && boundary == 0,
           "every saved row comes in the grid");
    if (offset == 0 && first_pass_without_room)
      return Prefill(state, prompt, offset, grid.front() - offset);
    if (offset == 0)
      budget = std::min(budget, pass_rows) - first_pass_short;
    const auto step = Prefill(state, prompt, offset, budget);
    auto& fake = RequireFakeState(state);
    const auto end = std::exchange(fake.position, 0);
    const auto frontier = std::exchange(fake.frontier, 90);
    while (!grid.empty() && grid.back() >= end)
      grid = grid.first(grid.size() - 1);
    for (const std::size_t row : grid) {
      fake.position = row;
      capture(row);
    }
    fake.position = end;
    fake.frontier = frontier;
    views.emplace_back(grid.begin(), grid.end());
    return step;
  }
};

// The rows a prompt is saved at cost no pass of their own when the runner can
// go back to a row of a finished pass, and every saved row serves the same
// later prompts as one the prompt was cut at.
void TestSavedRowsKeepThePassWhole() {
  constexpr std::size_t kSize = 700, kStable = 690;
  const auto prompt_edited_at = [&](std::size_t edit) {
    std::vector<TextRunnerToken> prompt(kSize);
    for (std::size_t i = 0; i < kSize; ++i)
      prompt[i] = static_cast<TextRunnerToken>(1 + i % 50 + (i >= edit));
    return prompt;
  };
  using Views = std::vector<std::vector<std::size_t>>;
  using Spans = std::vector<std::size_t>;
  std::vector<Spans> reuse;
  for (const bool stands : {false, true}) {
    auto stats = std::make_shared<FakeStats>();
    auto runner = std::make_shared<StandingRunner<SnapshotRunner>>(
        stats, 64, 256, 64 * sizeof(FakeSnapshot));
    runner->stands = stands;
    TextRunnerPool pool(runner, 1);
    auto request =
        pool.Acquire(prompt_edited_at(kSize), {}, {}, {}, true, kStable);
    while (!request.prefill_complete())
      (void)request.Prefill(kSize);
    request.Commit();
    if (stands) {
      Expect(stats->prefill_spans == Spans{512, 188},
             "only the pass limit cuts a prompt");
      Expect(runner->views == Views{{100, 300, 400}, {kStable}},
             "every planned row is saved behind the pass that holds it");
    } else {
      Expect(stats->prefill_spans == Spans{100, 200, 100, 290, 10} &&
                 runner->views.empty(),
             "a runner without the capability is cut at every planned row");
    }
    auto& rows = reuse.emplace_back();
    for (const std::size_t edit : {50U, 100U, 299U, 300U, 450U, 690U, 695U}) {
      auto next =
          pool.Acquire(prompt_edited_at(edit), {}, {}, {}, true, kStable);
      rows.push_back(next.cached_prompt_tokens());
      next.Invalidate();
    }
  }
  Expect(reuse[0] == reuse[1] &&
             reuse[1] == Spans{0, 100, 100, 300, 400, kStable, kStable},
         "a row saved behind its pass serves what a cut one serves");

  {
    // Rows the runner cannot go back to stay cuts, also behind one it can.
    auto stats = std::make_shared<FakeStats>();
    auto runner = std::make_shared<StandingRunner<SnapshotRunner>>(
        stats, 64, 256, 64 * sizeof(FakeSnapshot));
    runner->view_limit = 1;
    TextRunnerPool pool(runner, 1);
    auto request =
        pool.Acquire(prompt_edited_at(kSize), {}, {}, {}, true, kStable);
    while (!request.prefill_complete())
      (void)request.Prefill(kSize);
    Expect(stats->prefill_spans == Spans{300, 390, 10} &&
               runner->views == Views{{100}, {400}},
           "a refused row ends the pass before it");
    request.Commit();
  }
  {
    // A row the pass does not reach after all is saved behind the next one.
    auto stats = std::make_shared<FakeStats>();
    auto runner = std::make_shared<StandingRunner<SnapshotRunner>>(
        stats, 64, 256, 64 * sizeof(FakeSnapshot));
    runner->first_pass_short = 150;
    TextRunnerPool pool(runner, 1);
    auto request =
        pool.Acquire(prompt_edited_at(kSize), {}, {}, {}, true, kStable);
    while (!request.prefill_complete())
      (void)request.Prefill(kSize);
    Expect(stats->prefill_spans == Spans{362, 338} &&
               runner->views == Views{{100, 300}, {400, kStable}},
           "a row past the end of its pass stays planned");
    request.Commit();
  }
  {
    // Without room for the rows the pass ends at the first one. That row is
    // saved as a cut, the others behind the next pass: none is lost.
    auto stats = std::make_shared<FakeStats>();
    auto runner = std::make_shared<StandingRunner<SnapshotRunner>>(
        stats, 64, 256, 64 * sizeof(FakeSnapshot));
    runner->first_pass_without_room = true;
    TextRunnerPool pool(runner, 1);
    auto request =
        pool.Acquire(prompt_edited_at(kSize), {}, {}, {}, true, kStable);
    while (!request.prefill_complete())
      (void)request.Prefill(kSize);
    Expect(stats->prefill_spans == Spans{100, 512, 88} &&
               runner->views == Views{{300, 400}, {kStable}},
           "a pass without room for its rows ends at the first");
    request.Commit();
    Spans rows;
    for (const std::size_t edit : {299U, 300U, 450U, 690U}) {
      auto next =
          pool.Acquire(prompt_edited_at(edit), {}, {}, {}, true, kStable);
      rows.push_back(next.cached_prompt_tokens());
      next.Invalidate();
    }
    Expect(rows == Spans{100, 300, 400, kStable},
           "every planned row is saved although the first pass had no room");
  }
  // A runner whose replies depend on its cuts keeps them when the server has
  // several sessions, and reads a prompt whole when it has one.
  for (const std::size_t sessions : {1U, 2U}) {
    auto stats = std::make_shared<FakeStats>();
    auto runner = std::make_shared<StandingRunner<SnapshotRunner>>(
        stats, 64, 256, 64 * sizeof(FakeSnapshot));
    runner->fixed_cuts = true;
    TextRunnerPool pool(runner, sessions);
    auto request =
        pool.Acquire(prompt_edited_at(kSize), {}, {}, {}, true, kStable);
    while (!request.prefill_complete())
      (void)request.Prefill(kSize);
    request.Commit();
    if (sessions == 1) {
      Expect(stats->prefill_spans == Spans{512, 188},
             "one session: only the pass limit cuts a prompt");
    } else {
      Expect(stats->prefill_spans == Spans{100, 200, 100, 290, 10} &&
                 runner->views.empty(),
             "several sessions: fixed cuts stay where they are");
    }
  }
  {
    // With a disk store: a turn after a restart starts at the stable row.
    TemporaryDirectory directory;
    const TextRunnerDiskCacheOptions disk_cache{
        .directory = directory.path(),
        .capacity_bytes = 1U << 20,
        .staging_capacity_bytes = 1U << 20,
    };
    auto stats = std::make_shared<FakeStats>();
    using Runner = StandingRunner<PersistentSnapshotRunner>;
    {
      TextRunnerPool pool(std::make_shared<Runner>(stats, "artifact-A"), 1,
                          disk_cache);
      auto request =
          pool.Acquire(prompt_edited_at(kSize), {}, {}, {}, true, kStable);
      while (!request.prefill_complete())
        (void)request.Prefill(kSize);
      Expect(request.Commit().disk_queued_bytes > 0 &&
                 stats->prefill_spans == Spans{512, 188},
             "the disk store does not cut the prompt either");
    }
    TextRunnerPool restarted(std::make_shared<Runner>(stats, "artifact-A"), 1,
                             disk_cache);
    auto next =
        restarted.Acquire(prompt_edited_at(695), {}, {}, {}, true, kStable);
    Expect(next.cache_disk_hit() && next.cached_prompt_tokens() == kStable,
           "the next turn finds the stable row on disk");
    next.Invalidate();
  }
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

/// The choice between a copy in memory and a longer one on disk.
void TestLongerPrefixPrice() {
  using superroc::server::LongerPrefixPrice;
  constexpr std::size_t kMemory = 22'528;
  constexpr std::size_t kDisk = 48'075;
  constexpr std::size_t kFile = 525'228'266;
  const auto start = LongerPrefixPrice::Clock::now();
  LongerPrefixPrice fresh;
  Expect(fresh.ReadSeconds(kMemory, kDisk, kFile, start) > 1.0,
         "before any measurement 25,547 tokens pay for half a gigabyte");
  Expect(fresh.ReadSeconds(kDisk, kDisk, kFile, start) == 0.0 &&
             fresh.ReadSeconds(kDisk, kMemory, 1, start) == 0.0,
         "memory wins against an equal or shorter prefix on disk");
  Expect(fresh.ReadSeconds(kDisk - 100, kDisk, kFile, start) == 0.0,
         "a hundred tokens do not pay for half a gigabyte");

  LongerPrefixPrice fast_prompt;
  fast_prompt.NotePrompt(500, 0.001);
  fast_prompt.NotePrompt(48'000, 0.0);
  Expect(fast_prompt.ReadSeconds(kMemory, kDisk, kFile, start) > 1.0,
         "a short prompt says nothing about the rate");
  fast_prompt.NotePrompt(48'000, 0.48);
  Expect(fast_prompt.ReadSeconds(kMemory, kDisk, kFile, start) == 0.0,
         "at 100,000 tokens a second the prompt is the faster way");
  fast_prompt.NoteRead(kFile, kFile / 10e9, start);
  Expect(fast_prompt.ReadSeconds(kMemory, kDisk, kFile, start) > 0.0,
         "a disk measured fast enough turns the choice");

  LongerPrefixPrice slow_disk;
  slow_disk.NoteRead(4096, 1.0, start);
  Expect(slow_disk.ReadSeconds(kMemory, kDisk, kFile, start) > 1.0,
         "a small file says nothing about the rate");
  slow_disk.NoteRead(kFile, 30.0, start);
  Expect(slow_disk.ReadSeconds(kMemory, kDisk, kFile, start) == 0.0,
         "a disk measured slow is not read again for the same tokens");
  slow_disk.NotePrompt(48'000, 480.0);
  Expect(slow_disk.ReadSeconds(kMemory, kDisk, kFile, start) > 100.0,
         "a slow prompt makes even a slow disk worth its read");
  LongerPrefixPrice late;
  late.NoteGivenUp(start);
  Expect(late.ReadSeconds(kMemory, kDisk, kFile, start) == 0.0,
         "after a read given up the server stays with memory");
  Expect(late.ReadSeconds(kMemory, kDisk, kFile,
                          start + std::chrono::minutes(11)) > 1.0,
         "a disk that was slow once gets another try later");
}

/// Memory often keeps only an early point of a long conversation while the
/// disk holds all of it. The hit in memory must not end the search.
void TestLongerDiskPrefixBeatsAnEarlyPointInMemory() {
  class RefusingRunner final : public PersistentSnapshotRunner {
  public:
    using PersistentSnapshotRunner::PersistentSnapshotRunner;
    // Long prompts cost time here too, or no read would ever pay.
    TextPrefillStep Prefill(TextRunnerState& state,
                            std::span<const TextRunnerToken> prompt,
                            std::size_t offset,
                            std::size_t max_input_tokens) const override {
      if (prompt.size() - offset > 1024)
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
      return PersistentSnapshotRunner::Prefill(state, prompt, offset,
                                               max_input_tokens);
    }
    void RestorePersistentSnapshot(
        TextRunnerState& state,
        std::span<const std::uint8_t> payload) const override {
      PersistentSnapshotRunner::RestorePersistentSnapshot(state, payload);
      ++restores;
      if (!refuse)
        return;
      RequireFakeState(state).position = 7;
      throw std::runtime_error("injected restore failure");
    }
    bool refuse{false};
    mutable std::size_t restores{0};
  };
  constexpr std::size_t kMemory = 22'528;
  constexpr std::size_t kDisk = 48'075;
  std::vector<TextRunnerToken> chat(kDisk + 17);
  for (std::size_t i = 0; i < chat.size(); ++i)
    chat[i] = static_cast<TextRunnerToken>(1 + i % 50);
  const auto first = [&chat](std::size_t count) {
    return std::vector<TextRunnerToken>(chat.begin(), chat.begin() + count);
  };
  const auto serve = [](TextRunnerPool& pool,
                        std::vector<TextRunnerToken> prompt) {
    auto request = pool.Acquire(std::move(prompt));
    while (!request.prefill_complete())
      (void)request.Prefill(65'536);
    request.Commit();
  };
  enum class Disk : std::uint8_t { kLonger, kEqual, kShorter, kBad, kRefused };
  for (const auto disk : {Disk::kLonger, Disk::kEqual, Disk::kShorter,
                          Disk::kBad, Disk::kRefused}) {
    const std::string what = "disk case " + std::to_string(int(disk));
    TemporaryDirectory directory;
    TextRunnerDiskCacheOptions options{.directory = directory.path(),
                                       .capacity_bytes = 1 << 24,
                                       .staging_capacity_bytes = 1 << 22};
    if (disk != Disk::kShorter) {
      TextRunnerPool writer(std::make_shared<PersistentSnapshotRunner>(
                                std::make_shared<FakeStats>(), "longer",
                                sizeof(FakeSnapshot) - 1, 65'536),
                            1, options);
      serve(writer, first(kDisk));
    }
    std::filesystem::path damaged;
    if (disk == Disk::kBad) {
      for (const auto& file :
           std::filesystem::directory_iterator(directory.path())) {
        if (file.path().extension() != ".kvc" ||
            file.file_size() < kDisk * sizeof(TextRunnerToken))
          continue;
        damaged = file.path();
        std::fstream bytes(damaged,
                           std::ios::in | std::ios::out | std::ios::binary);
        bytes.seekg(-1, std::ios::end);
        const char last = static_cast<char>(bytes.get());
        bytes.seekp(-1, std::ios::end);
        bytes.put(static_cast<char>(last ^ 1));
      }
      Expect(!damaged.empty(), what + ": the stored conversation is damaged");
    }
    // Memory holds more than the disk only where the disk skips a step.
    if (disk == Disk::kShorter)
      options.min_checkpoint_step_tokens = kDisk;
    auto stats = std::make_shared<FakeStats>();
    auto runner =
        std::make_shared<RefusingRunner>(stats, "longer", 4096, 65'536);
    runner->refuse = disk == Disk::kRefused;
    TextRunnerPool pool(runner, 1, options);
    serve(pool, first(kMemory));
    if (disk == Disk::kEqual || disk == Disk::kShorter)
      serve(pool, first(kDisk));
    // Another conversation takes the live state, as it does in a server.
    serve(pool, {51, 52, 53});
    // Its file is the last one the writer makes.
    const auto files = [&directory] {
      return std::ranges::count_if(
          std::filesystem::directory_iterator(directory.path()),
          [](const auto& file) { return file.path().extension() == ".kvc"; });
    };
    for (int wait = 0;
         wait < 2000 && files() < (disk == Disk::kShorter ? 2 : 3); ++wait)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));

    const bool from_disk = disk == Disk::kLonger;
    const std::size_t expected =
        disk == Disk::kBad || disk == Disk::kRefused ? kMemory : kDisk;
    const std::size_t before = runner->restores;
    auto next = pool.Acquire(chat);
    Expect(next.cache_hit() && next.cached_prompt_tokens() == expected &&
               next.cache_disk_hit() == from_disk,
           what + ": the longer prefix serves, from memory when it is there");
    Expect(runner->restores - before ==
                   (disk == Disk::kLonger || disk == Disk::kRefused ? 1 : 0) &&
               (damaged.empty() || !std::filesystem::exists(damaged)),
           what + ": the disk was read where it holds more, and only there");
    std::size_t read = 0;
    while (!next.prefill_complete())
      read += next.Prefill(65'536).consumed_tokens;
    Expect(read == chat.size() - expected,
           what + ": the state stands where the request says");
    next.Commit();
  }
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
          runner->Descriptor().persistence->compatibility_identity.size(),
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

// A disk tier nobody gave a size takes it from the model: the runner is asked
// for a conversation of at most its own context, with a state in hand. A given
// size stays, and the model is asked only for its whole context, which every
// load compares with the RAM budget.
void TestAutomaticDiskCacheIsSizedFromTheModel() {
  class SizedRunner final : public PersistentSnapshotRunner {
  public:
    SizedRunner(std::shared_ptr<FakeStats> stats, std::size_t max_context)
        : PersistentSnapshotRunner(std::move(stats), "sized", 256,
                                   max_context) {}
    std::optional<std::size_t> SavedConversationBytes(
        std::size_t tokens, const TextRunnerState* state) const override {
      asked.push_back(tokens);
      asked_with_state = state != nullptr;
      return tokens * (std::size_t{64} << 10);
    }
    mutable std::vector<std::size_t> asked;
    mutable bool asked_with_state{false};
  };

  constexpr std::size_t gib = std::size_t{1} << 30;
  namespace fs = std::filesystem;
  const auto root = fs::temp_directory_path() /
                    ("superroc-disk-size-" + std::to_string(::getpid()));
  const auto start = [&](std::size_t max_context,
                         std::optional<std::uint64_t> room) {
    fs::remove_all(root);
    auto runner = std::make_shared<SizedRunner>(std::make_shared<FakeStats>(),
                                                max_context);
    std::ostringstream startup_log;
    auto* previous = std::clog.rdbuf(startup_log.rdbuf());
    {
      TextRunnerPool pool(runner, 1,
                          superroc::server::TextRunnerDiskCacheOptions{
                              .directory = root,
                              .capacity_bytes = 5 * gib,
                              .staging_capacity_bytes = std::size_t{1} << 20,
                              .automatic = true,
                              .automatic_room_bytes = room});
    }
    std::clog.rdbuf(previous);
    return std::pair(runner, startup_log.str());
  };
  const auto capacity = [](std::size_t bytes) {
    return "event=disk_cache_configured capacity_bytes=" +
           std::to_string(bytes) + " ";
  };

  // 24,576 tokens at 64 KiB each are 1.5 GiB, 16 of them 24 GiB.
  auto [large, large_log] = start(262144, 100 * gib);
  Expect(large->asked == std::vector<std::size_t>{24576, 262144} &&
             large->asked_with_state,
         "the model is asked once for a 24K-token conversation and once for "
         "its whole context, with a state");
  Expect(large_log.find(
             "event=cache_disk_sized bytes=" + std::to_string(24 * gib) +
             " reason=conversations ") != std::string::npos &&
             large_log.find(capacity(24 * gib)) != std::string::npos,
         "the store takes 16 conversations and the start log says so");
  auto [tight, tight_log] = start(262144, 20 * gib);
  Expect(tight_log.find(" reason=free_space ") != std::string::npos &&
             tight_log.find(capacity(20 * gib)) != std::string::npos,
         "a nearly full disk limits the size");
  auto [small, small_log] = start(2048, 100 * gib);
  Expect(small->asked == std::vector<std::size_t>{2048, 2048} &&
             small_log.find(capacity(8 * gib)) != std::string::npos,
         "a short context is never asked past its end and keeps 8 GiB");
  auto [given, given_log] = start(262144, std::nullopt);
  Expect(given->asked == std::vector<std::size_t>{262144} &&
             given_log.find("event=cache_disk_sized") == std::string::npos &&
             given_log.find(capacity(5 * gib)) != std::string::npos,
         "a given size is used as it is");
  fs::remove_all(root);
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
  Expect(prepared.BindConstraint(other) != binding &&
             prepared.BindConstraint(grammar) == binding,
         "each grammar has a mask store of its own, and finds it again");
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

void TestChannelReplies() {
  // A family that answers in channel messages closes its thought with <|eom|>,
  // not </think>, and names the recipient of every message.
  using namespace superroc::tokenization;
  using superroc::server::TextGenerationBackend;
  class ChannelRunner final : public FakeRunner {
  public:
    ChannelRunner() : FakeRunner(std::make_shared<FakeStats>()) {}
    superroc::sampling::JsonConstraint::ToolFormat ToolFormat() const override {
      return superroc::sampling::JsonConstraint::ToolFormat::kQwen;
    }
    bool MuseChannelParse() const override { return true; }
    bool CommentaryChannel() const override { return commentary; }
    bool TemplateHoldsSchema() const override { return template_holds_schema; }
    bool UnconstrainedNativeTools() const override { return true; }
    std::uint32_t VocabularySize() const override { return 256; }
    TextGenerationBackend::InitialOutputState InitialOutputState(
        const ChatRequest& request) const override {
      return request.reasoning.enabled.value_or(true)
                 ? TextGenerationBackend::InitialOutputState::kReasoning
                 : TextGenerationBackend::InitialOutputState::kContent;
    }
    std::shared_ptr<const superroc::sampling::ConstraintVocabulary>
    BuildConstraintVocabulary() const override {
      return std::make_shared<superroc::sampling::ConstraintVocabulary>(
          256, [](std::uint32_t id) {
            return superroc::sampling::ConstraintVocabulary::Piece{
                std::string(1, static_cast<char>(id)), false};
          });
    }
    bool commentary{true};
    bool template_holds_schema{false};
  };
  ChannelRunner runner;
  // What the server writes of the answer's form goes behind the client's system
  // message. A template with a place for the schema gets it there instead; the
  // description, and the wish for any JSON object, have no place in it.
  for (const bool holds : {false, true}) {
    for (const bool schema : {false, true}) {
      for (const bool tools : {false, true}) {
        for (const std::string description : {"", "Kelvin only."}) {
          runner.template_holds_schema = holds;
          ChatRequest request({{ChatRole::kSystem, "Be brief."},
                               {ChatRole::kUser, "How warm is it?"}});
          request.response_format =
              schema
                  ? superroc::sampling::JsonConstraint::Compile(
                        superroc::json::parse(
                            R"({"type":"object","properties":{"t":{)"
                            R"("type":"integer","description":"K"}},"required":["t"],)"
                            R"("additionalProperties":false})"),
                        false)
                  : superroc::sampling::JsonConstraint::Object();
          request.response_format_description = description;
          if (tools)
            request.tools = {{.name = "look", .parameters_json = "{}"}};
          superroc::sampling::SamplingConfig sampling;
          const auto sent = superroc::server::ConstrainChatRequest(
              request, runner, &sampling);
          std::string expected = description;
          if (!holds || !schema) {
            expected += (description.empty() ? "" : "\n\n") +
                        request.response_format->prompt();
            if (tools)
              expected +=
                  " The JSON response schema applies to the final "
                  "answer.";
          }
          if (!expected.empty())
            expected.insert(0, "\n\n");
          Expect(sent && sent->messages.size() == 2 &&
                     sent->messages.front().content == "Be brief." &&
                     sent->messages.front().framing_suffix == expected,
                 "the instructions for the form of the answer: " +
                     (sent ? sent->messages.front().framing_suffix
                           : std::string("none")));
          Expect(
              sent &&
                  sent->response_format->schema() ==
                      (schema ? R"({"type": "object", "properties": )"
                                R"({"t": {"type": "integer", )"
                                R"("description": "K"}}, "required": ["t"], )"
                                R"("additionalProperties": false})"
                              : ""),
              "the schema in the spelling of a template");
        }
      }
    }
  }
  runner.template_holds_schema = false;
  const std::string json = R"({"capital":"Paris"})";
  const std::string thought = " to=self<|message|>Paris.<|eom|>";
  const std::string to_user = "<|start|>assistant to=user<|message|>";
  const std::string call =
      "get_weather<|message|><atem:function_calls>\n<atem:invoke "
      "name=\"get_weather\">\n</atem:invoke>\n</atem:function_calls>";
  // With a response format the schema holds the message to the user, the reply
  // ends with it, and calls stay possible when tools are offered.
  for (const bool thinking : {true, false}) {
    for (const bool tools : {false, true}) {
      ChatRequest request({{ChatRole::kUser, "Capital of France?"}});
      request.reasoning.enabled = thinking;
      request.response_format = superroc::sampling::JsonConstraint::Object();
      if (tools)
        request.tools = {
            {.name = "get_weather",
             .parameters_json = R"({"type":"object","properties":{}})"}};
      superroc::sampling::SamplingConfig sampling;
      const auto constrained =
          superroc::server::ConstrainChatRequest(request, runner, &sampling);
      Expect(constrained && sampling.constraint,
             "a channel reply is held to its response format");
      const auto& grammar = *sampling.constraint->grammar;
      const auto accepts = [&](const std::string& text) {
        auto state = grammar.Start();
        for (const unsigned char byte : text)
          state = grammar.Advance(state, byte);
        return grammar.Complete(state);
      };
      // The text behind each prompt: the header is open, or written.
      const std::string direct = thinking || tools ? " to=user<|message|>" : "";
      Expect(accepts(direct + json), "the answer may come at once");
      Expect(!accepts(direct + "Paris"), "the answer follows the schema");
      Expect(accepts(thought + to_user + json) == thinking,
             "a thought may come first only with thinking on");
      Expect(!accepts(thought + to_user + "Paris"),
             "the schema holds behind a thought too");
      Expect(!accepts(thought) || tools, "a thought alone is no answer");
      Expect(accepts((thinking ? thought + "<|start|>assistant" : "") +
                     " to=" + call) == tools,
             "a call may end the reply only when tools are offered");
      Expect(
          !accepts(" to=commentary<|message|>I look.<|eom|>" + to_user + json),
          "words in front of the answer would spoil its JSON");
    }
  }

  // Without one the grammar only says whom a message may go to, and only where
  // the model does not settle that in a thought of its own.
  using Choice = ChatRequest::ToolChoice;
  const auto grammar_of = [&](bool thinking, Choice choice,
                              std::optional<std::uint32_t> budget) {
    ChatRequest request({{ChatRole::kUser, "Weather in Oslo?"}});
    request.reasoning.enabled = thinking;
    request.reasoning.budget_tokens = budget;
    request.tool_choice = choice;
    request.tools = {
        {.name = "get_weather",
         .parameters_json = R"({"type":"object","properties":{}})"}};
    superroc::sampling::SamplingConfig sampling;
    Expect(!superroc::server::ConstrainChatRequest(request, runner, &sampling),
           "the prompt stays as it is");
    return sampling.constraint ? sampling.constraint->grammar : nullptr;
  };
  const auto accepts = [](const auto& grammar, const std::string& text) {
    auto state = grammar->Start();
    for (const unsigned char byte : text)
      state = grammar->Advance(state, byte);
    return grammar->Complete(state);
  };
  const std::string next = "<|start|>assistant to=";
  const std::string word = " to=commentary<|message|>I look.<|eom|>";
  Expect(!grammar_of(true, Choice::kAuto, std::nullopt) &&
             !grammar_of(true, Choice::kNone, 16) &&
             !grammar_of(false, Choice::kNone, std::nullopt),
         "a model that thinks as it likes, or has no tools, is left alone");
  const auto off = grammar_of(false, Choice::kAuto, std::nullopt);
  Expect(off && accepts(off, " to=user<|message|>Cold.") &&
             accepts(off, " to=" + call) && accepts(off, word + next + call),
         "with thinking off the model answers, calls, or says a word first");
  // Words in a message to a tool are neither a call nor shown to anybody.
  for (const auto& grammar :
       {off, grammar_of(false, Choice::kRequired, std::nullopt),
        grammar_of(true, Choice::kAuto, 16)})
    Expect(!accepts(grammar, " to=get_weather<|message|>I look it up."),
           "a message to a tool is a call");
  Expect(!accepts(off, " to=self<|message|>Hm.") &&
             !accepts(off, word + next + "self<|message|>Hm.") &&
             !accepts(off, " to=get_rain<|message|>"),
         "it neither thinks nor calls a tool that does not exist");
  const auto must = grammar_of(false, Choice::kRequired, std::nullopt);
  Expect(
      must && accepts(must, " to=" + call) && accepts(must, word + next + call),
      "a required call may have a word in front");
  Expect(!accepts(must, " to=user<|message|>Cold.") && !accepts(must, word),
         "a required call cannot become a message to the user");
  const auto must_thinking = grammar_of(true, Choice::kRequired, std::nullopt);
  Expect(must_thinking && accepts(must_thinking, thought + next + call) &&
             !accepts(must_thinking, thought + to_user + "Cold.") &&
             !accepts(must_thinking, thought),
         "nor can it behind a thought");
  const auto budget = grammar_of(true, Choice::kAuto, 16);
  Expect(budget && accepts(budget, thought + next + call) &&
             accepts(budget, thought + to_user + "Cold.") &&
             accepts(budget, "<|eom|>" + to_user + "Cold."),
         "a budget may close the thought anywhere, a header included");
  // A client that takes one call at a time: a grammar that holds the messages
  // ends the reply behind the first call. The switch alone asks for none.
  const auto one_call = [&](bool thinking, Choice choice) {
    ChatRequest request({{ChatRole::kUser, "Weather in Oslo and Lima?"}});
    request.reasoning.enabled = thinking;
    request.tool_choice = choice;
    request.parallel_tool_calls = false;
    request.tools = {
        {.name = "get_weather",
         .parameters_json = R"({"type":"object","properties":{}})"}};
    superroc::sampling::SamplingConfig sampling;
    Expect(!superroc::server::ConstrainChatRequest(request, runner, &sampling),
           "the prompt stays as it is for one call");
    return sampling.constraint ? sampling.constraint->grammar : nullptr;
  };
  const std::string two =
      "get_weather<|message|><atem:function_calls>\n<atem:invoke "
      "name=\"get_weather\">\n</atem:invoke>\n<atem:invoke "
      "name=\"get_weather\">\n</atem:invoke>\n</atem:function_calls>";
  for (const bool thinking : {false, true}) {
    const std::string before =
        thinking ? thought + "<|start|>assistant to=" : " to=";
    for (const auto choice : {Choice::kAuto, Choice::kRequired}) {
      const auto one = one_call(thinking, choice);
      if (thinking && choice == Choice::kAuto) {
        Expect(!one, "a model that thinks and may call writes freely");
        continue;
      }
      Expect(one && accepts(one, before + call), "one call is a whole reply");
      Expect(!accepts(one, before + call + "<|eom|>" + next + call) &&
                 !accepts(one, before + two),
             "a second call is refused, in its own message or in the first");
      Expect(accepts(one, before + "user<|message|>Cold.") ==
                 (choice == Choice::kAuto),
             "an answer without a call stays possible unless one is required");
    }
    Expect(!one_call(thinking, Choice::kNone), "no tools, no grammar");
  }
  Expect(accepts(off, " to=" + two) &&
             accepts(off, " to=" + call + "<|eom|>" + next + call),
         "a client that takes several calls still gets them");

  // The end that a spent budget writes with tools.
  const std::string cut = superroc::server::GlimmerForcedEndWithTools();
  Expect(
      accepts(budget, " to=self<|message|>Hm" + cut + " to=" + call) &&
          accepts(budget,
                  " to=self<|message|>Hm" + cut + " to=user<|message|>Cold.") &&
          accepts(must_thinking, " to=self<|message|>Hm" + cut + " to=" + call),
      "behind a spent budget the model calls or answers");
  // A budget of nothing is thinking off, for the prompt as well.
  ChatRequest nothing({{ChatRole::kUser, "Weather in Oslo?"}});
  nothing.reasoning.enabled = true;
  nothing.reasoning.budget_tokens = 0;
  superroc::sampling::SamplingConfig plain;
  Expect(!superroc::server::ConstrainChatRequest(nothing, runner, &plain) &&
             !plain.constraint,
         "without tools a budget of nothing stays a budget");
  nothing.tools = {
      {.name = "get_weather", .parameters_json = R"({"type":"object"})"}};
  const auto direct =
      superroc::server::ConstrainChatRequest(nothing, runner, &plain);
  Expect(direct && direct->reasoning.enabled == false &&
             !direct->reasoning.budget_tokens && plain.constraint &&
             !accepts(plain.constraint->grammar, " to=self<|message|>Hm.") &&
             accepts(plain.constraint->grammar, " to=" + call),
         "with tools a budget of nothing is thinking off");
  // With a response format too: the prompt and the grammar follow the same
  // request.
  nothing.response_format = superroc::sampling::JsonConstraint::Object();
  superroc::sampling::SamplingConfig formed;
  const auto json_direct =
      superroc::server::ConstrainChatRequest(nothing, runner, &formed);
  Expect(json_direct && json_direct->reasoning.enabled == false &&
             !json_direct->reasoning.budget_tokens && formed.constraint &&
             !accepts(formed.constraint->grammar, " to=self<|message|>Hm.") &&
             accepts(formed.constraint->grammar, " to=" + call) &&
             accepts(formed.constraint->grammar, " to=user<|message|>" + json),
         "with tools and a response format as well");
  // A function may have the name of a reader of the model's own messages. Only
  // "self" cannot be called: that message is the thought.
  const auto called = [&](std::vector<std::string> names, Choice choice) {
    ChatRequest request({{ChatRole::kUser, "Who is it?"}});
    for (const auto& name : names)
      request.tools.push_back({.name = name, .parameters_json = "{}"});
    request.tool_choice = choice;
    request.reasoning.enabled = false;
    superroc::sampling::SamplingConfig config;
    (void)superroc::server::ConstrainChatRequest(request, runner, &config);
    return config.constraint->grammar;
  };
  for (const std::string name : {"user", "commentary"}) {
    const std::string to = " to=" + name + "<|message|>";
    const std::string named = std::string(kGlimmerCallStart) + name + "\">";
    const auto free = called({name}, Choice::kAuto);
    const auto must = called({name}, Choice::kRequired);
    Expect(accepts(free, to + named) && accepts(must, to + named) &&
               !accepts(must, to + "It is me."),
           "a function named " + name + " can be called");
    Expect(name != "user" || accepts(free, to + "It is me."),
           "and the user can be answered");
  }
  const std::string to_self = " to=self<|message|>";
  Expect(
      !accepts(called({"self"}, Choice::kAuto), to_self) &&
          accepts(called({"self"}, Choice::kAuto), " to=user<|message|>Me.") &&
          !accepts(called({"self", "get_weather"}, Choice::kRequired),
                   to_self) &&
          accepts(called({"self", "get_weather"}, Choice::kRequired),
                  " to=" + call),
      "a function named self is offered and not called");
  std::string refusal;
  try {
    (void)called({"self"}, Choice::kRequired);
  } catch (const std::invalid_argument& error) {
    refusal = error.what();
  }
  Expect(refusal.find("'self'") != std::string::npos,
         "a call of it cannot be required: " + refusal);
  // Glimmer 1.0 has no such messages.
  runner.commentary = false;
  Expect(!accepts(grammar_of(false, Choice::kAuto, std::nullopt),
                  word + next + call),
         "a recipient the model's template does not name is refused");
}

void TestReplySpansFollowTheFamily() {
  // Where a raw reply holds its thought: the stop sequences and the count of
  // thinking tokens both read it from here.
  using namespace superroc::tokenization;
  using superroc::server::CountThinkingTokens;
  using superroc::server::ReplySpansFor;
  using superroc::server::TextGenerationBackend;
  using State = TextGenerationBackend::InitialOutputState;
  class FamilyRunner final : public FakeRunner {
  public:
    FamilyRunner() : FakeRunner(std::make_shared<FakeStats>()) {}
    bool MuseChannelParse() const override { return channels; }
    bool InklingBlockParse() const override { return blocks; }
    bool Gemma4ChannelParse() const override { return thought_channel; }
    ReasoningTags ReasoningBudgetTags() const override { return tags; }
    bool channels{false};
    bool blocks{false};
    bool thought_channel{false};
    ReasoningTags tags{"<think>", "</think>", {"</think>", "<tool_call>"}};
  };
  const auto count = [](const FamilyRunner& runner, State state, bool tools,
                        const std::vector<std::string>& reply) {
    ChatRequest request({{ChatRole::kUser, "Go."}});
    if (tools)
      request.tools = {{.name = "look"}};
    return CountThinkingTokens(ReplySpansFor(runner, request, state), reply,
                               [](const std::string& token) { return token; });
  };
  FamilyRunner prompt_opens;
  Expect(count(prompt_opens, State::kReasoning, false,
               {"a", "b", "</think>", "c"}) == 2,
         "a thought opened by the prompt is counted up to its end");
  Expect(count(prompt_opens, State::kReasoning, true,
               {"a", "<tool_call>", "b"}) == 1,
         "a call ends the thought");
  Expect(count(prompt_opens, State::kReasoning, false,
               {"a", "<tool_call>", "b"}) == 3,
         "without tools a call tag is text of the thought");
  Expect(count(prompt_opens, State::kContent, false,
               {"<think>", "a", "</think>"}) == 0,
         "with thinking off and closed by the prompt a tag is answer text");
  FamilyRunner model_opens;
  model_opens.tags.model_opens = true;
  for (const auto state : {State::kAuto, State::kContent})
    Expect(count(model_opens, state, false,
                 {"<think>", "a", "b", "</think>", "c"}) == 2,
           "a thought the model opens is counted in every state");
  Expect(count(model_opens, State::kAuto, false, {"a", "b"}) == 0,
         "no thought, no thinking tokens");
  FamilyRunner brackets;
  brackets.tags = superroc::server::NemoChonkReasoningTags();
  Expect(count(brackets, State::kContent, false,
               {"[THINK]", "a", "b", "[/THINK]", "c"}) == 2,
         "a family with its own tags");
  FamilyRunner thought_channel;
  thought_channel.thought_channel = true;
  thought_channel.tags = superroc::server::Gemma4ReasoningTags();
  Expect(count(thought_channel, State::kAuto, false,
               {"<|channel>", "thought", "\n", "a", "<channel|>", "b"}) == 1,
         "a thought channel the model opens");
  Expect(count(thought_channel, State::kReasoning, false,
               {"a", "b", "<channel|>", "c"}) == 2,
         "a thought channel the prompt opened");
  FamilyRunner blocks;
  blocks.blocks = true;
  Expect(count(blocks, State::kContent, true,
               {"<|message_model|>", "<|content_thinking|>", "a",
                "<|end_message|>", "<|message_model|>", "look",
                "<|content_invoke_tool_json|>", "{}", "<|end_message|>"}) == 1,
         "a thought block");
  FamilyRunner channels;
  channels.channels = true;
  const std::vector<std::string> thought_and_answer = {
      " to",         "=self",   "<|message|>",        "a",
      "b",           "<|eom|>", "<|start|>assistant", " to=user",
      "<|message|>", "c"};
  Expect(count(channels, State::kReasoning, false, thought_and_answer) == 2,
         "a thought message");
  Expect(
      count(channels, State::kContent, true, {"user", "<|message|>", "c"}) == 0,
      "a message to the user after a prompt that ends in its header");
}

// The tags of a family on the shared chassis, as its runner asks for them.
superroc::server::TextModelRunner::ReasoningTags ChassisTags(
    const std::function<void(superroc::core::ModelConfig&)>& set,
    std::string_view lfm2 = {}, bool nanbeige = false) {
  superroc::core::ModelConfig config;
  set(config);
  const superroc::tokenization::Lfm2TemplateVariant* variant = nullptr;
  for (const auto& known : superroc::tokenization::kLfm2TemplateVariants)
    if (known.name == lfm2)
      variant = &known;
  Expect(lfm2.empty() || variant != nullptr, "the LFM2 variant exists");
  return superroc::server::QwenChassisReasoningTags(config, variant, nanbeige);
}

void TestEveryFamilyEndsItsThought() {
  // The tags each runner reports, from the function that it calls, against a
  // reply as its model writes it: two tokens of thought and an answer. Tags of
  // another family find no end, and the whole reply counts as thought.
  using namespace superroc::server;
  using State = TextGenerationBackend::InitialOutputState;
  namespace tok = superroc::tokenization;
  class FamilyRunner final : public FakeRunner {
  public:
    explicit FamilyRunner(ReasoningTags tags)
        : FakeRunner(std::make_shared<FakeStats>()), tags_(std::move(tags)) {}
    bool Gemma4ChannelParse() const override {
      return tags_.start.starts_with("<|channel>");
    }
    bool InklingBlockParse() const override {
      return tags_.start == "<|content_thinking|>";
    }
    bool MuseChannelParse() const override { return !tags_.opener_is_tag; }
    ReasoningTags ReasoningBudgetTags() const override { return tags_; }

  private:
    ReasoningTags tags_;
  };
  struct Family {
    std::string name;
    TextModelRunner::ReasoningTags tags;
    State state;
    std::vector<std::string> reply;
  };
  const std::vector<std::string> prompt_opened = {"a", "b", "</think>", "c"};
  const std::vector<std::string> model_opened = {"<think>", "a", "b",
                                                 "</think>", "c"};
  const std::vector<Family> families = {
      {"Qwen", ChassisTags([](auto&) {}), State::kReasoning, prompt_opened},
      {"Flash-Next", QwenReasoningTags(), State::kReasoning, prompt_opened},
      {"DeepSeek", DeepSeekReasoningTags(), State::kReasoning, prompt_opened},
      {"Ling 3", NativeCallReasoningTags("<|tool_call|>"), State::kReasoning,
       prompt_opened},
      {"Raon", NativeCallReasoningTags("<tool_call>"), State::kReasoning,
       prompt_opened},
      {"Nanbeige", ChassisTags([](auto&) {}, {}, true), State::kReasoning,
       prompt_opened},
      {"MiniCPM5", ChassisTags([](auto& config) { config.minicpm5 = true; }),
       State::kReasoning, prompt_opened},
      {"LFM2.5 24B", ChassisTags([](auto&) {}, "lfm2.5-24b-a2b"),
       State::kReasoning, prompt_opened},
      {"LFM2.5 8B", ChassisTags([](auto&) {}, "lfm2.5-8b-a1b"), State::kAuto,
       model_opened},
      {"Flint", ChassisTags([](auto& config) { config.flint = true; }),
       State::kAuto, model_opened},
      {"Flint, asked to think",
       ChassisTags([](auto& config) { config.flint = true; }),
       State::kReasoning, prompt_opened},
      {"North",
       ChassisTags([](auto& config) { config.cohere2moe = true; }),
       State::kReasoning,
       {"a", "b", "<|END_THINKING|>", "<|START_TEXT|>", "c"}},
      {"NemoChonk",
       NemoChonkReasoningTags(),
       State::kContent,
       {"[THINK]", "a", "b", "[/THINK]", "c"}},
      {"Gemma 4",
       Gemma4ReasoningTags(),
       State::kAuto,
       {"<|channel>", "thought\n", "a", "b", "<channel|>", "c"}},
      {"Inkling 2",
       ChassisTags([](auto& config) { config.inkling2 = true; }),
       State::kContent,
       {"<|content_thinking|>", "a", "b", "<|end_message|>",
        "<|message_model|>", "<|content_text|>", "c"}},
      {"Glimmer",
       ChassisTags([](auto& config) { config.attention_only = true; }),
       State::kReasoning,
       {" to", "=self", "<|message|>", "a", "b", "<|eom|>",
        "<|start|>assistant", " to=user", "<|message|>", "c"}}};
  for (const auto& family : families) {
    const FamilyRunner runner(family.tags);
    const auto spans = ReplySpansFor(
        runner, ChatRequest({{tok::ChatRole::kUser, "Go."}}), family.state);
    const auto count = CountThinkingTokens(
        spans, family.reply, [](const std::string& token) { return token; });
    Expect(count == 2, family.name + ": " + std::to_string(count) +
                           " tokens of thought instead of 2");
    // The end that a spent budget writes ends the thought too.
    if (runner.MuseChannelParse())
      continue;
    std::vector<std::string> forced(family.reply.begin(),
                                    std::ranges::find(family.reply, "b") + 1);
    forced.emplace_back(family.tags.forced_end);
    forced.emplace_back("c");
    Expect(
        CountThinkingTokens(
            spans, forced, [](const std::string& token) { return token; }) <= 3,
        family.name + ": the forced end leaves the thought open");
  }
}

// A vocabulary of single bytes and a few control tokens, with the thought tags
// of one family.
class ThoughtRunner : public FakeRunner {
public:
  using Format = superroc::sampling::JsonConstraint::ToolFormat;
  explicit ThoughtRunner(ReasoningTags tags, Format format = Format::kFlint)
      : FakeRunner(std::make_shared<FakeStats>()),
        tags_(std::move(tags)),
        format_(format) {}
  static constexpr std::array<std::string_view, 19> kControls{
      "<think>",
      "</think>",
      "<tool_call>",
      "</tool_call>",
      "[THINK]",
      "[/THINK]",
      "<|channel>",
      "<channel|>",
      "<|message_model|>",
      "<|content_thinking|>",
      "<|content_text|>",
      "<|content_invoke_tool_json|>",
      "<|end_message|>",
      "<|START_THINKING|>",
      "<|END_THINKING|>",
      "<|START_ACTION|>",
      "<|start|>",
      "<|message|>",
      "<|eom|>"};
  [[nodiscard]] static TextRunnerToken Control(std::string_view text) {
    const auto found = std::ranges::find(kControls, text);
    Expect(found != kControls.end(), "the control token exists");
    return static_cast<TextRunnerToken>(256 + (found - kControls.begin()));
  }
  std::vector<TextRunnerToken> Tokenize(std::string_view text) const override {
    std::vector<TextRunnerToken> tokens;
    while (!text.empty()) {
      const auto control = std::ranges::find_if(
          kControls,
          [&](std::string_view tag) { return text.starts_with(tag); });
      if (control != kControls.end()) {
        tokens.push_back(Control(*control));
        text.remove_prefix(control->size());
      } else {
        tokens.push_back(static_cast<unsigned char>(text.front()));
        text.remove_prefix(1);
      }
    }
    return tokens;
  }
  std::string Decode(std::span<const TextRunnerToken> tokens) const override {
    std::string text;
    for (const auto token : tokens)
      text += Text(token);
    return text;
  }
  std::uint32_t VocabularySize() const override {
    return 256 + static_cast<std::uint32_t>(kControls.size());
  }
  std::shared_ptr<const superroc::sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<superroc::sampling::ConstraintVocabulary>(
        VocabularySize(), [](std::uint32_t id) {
          return superroc::sampling::ConstraintVocabulary::Piece{Text(id),
                                                                 false};
        });
  }
  ReasoningTags ReasoningBudgetTags() const override { return tags_; }
  Format ToolFormat() const override { return format_; }
  superroc::server::TextGenerationBackend::InitialOutputState
  InitialOutputState(const ChatRequest&) const override {
    using State = superroc::server::TextGenerationBackend::InitialOutputState;
    return tags_.model_opens ? State::kAuto : State::kReasoning;
  }

private:
  static std::string Text(TextRunnerToken token) {
    return token < 256 ? std::string(1, static_cast<char>(token))
                       : std::string(kControls[token - 256]);
  }
  ReasoningTags tags_;
  Format format_;
};

// The controls of one request, armed as the server arms them, and its reply.
class ThoughtReply {
public:
  ThoughtReply(
      const ThoughtRunner& runner, const ChatRequest& request,
      std::string_view prompt,
      superroc::server::TextGenerationBackend::InitialOutputState initial)
      : runner_(runner), sampler_({}) {
    superroc::sampling::SamplingConfig sampling;
    (void)superroc::server::ConstrainChatRequest(request, runner, &sampling);
    superroc::server::ArmReasoningControls(runner, request, initial,
                                           runner.Tokenize(prompt), &sampling);
    sampler_ = superroc::sampling::SamplerState(std::move(sampling));
  }
  // The model wants to write `text`; whatever is forced goes first. Returns
  // what the reply holds then.
  const std::string& Write(std::string_view text) {
    for (const auto token : runner_.Tokenize(text)) {
      Force();
      Expect(!sampler_.IsBanned(token), "the model may write " +
                                            std::string(text) + " behind \"" +
                                            reply_ + "\"");
      Take(token);
    }
    Force();
    return reply_;
  }
  [[nodiscard]] bool Banned(std::string_view control) const {
    return sampler_.IsBanned(ThoughtRunner::Control(control));
  }
  [[nodiscard]] const superroc::sampling::SamplerState& sampler() const {
    return sampler_;
  }

private:
  void Force() {
    while (const auto forced = sampler_.ForcedToken())
      Take(*forced);
  }
  void Take(TextRunnerToken token) {
    sampler_.Accept(token);
    reply_ += runner_.Decode(std::span(&token, 1));
  }
  const ThoughtRunner& runner_;
  superroc::sampling::SamplerState sampler_;
  std::string reply_;
};

ChatRequest ShellRequest(
    std::optional<bool> thinking, std::optional<std::size_t> budget,
    ChatRequest::ToolChoice choice = ChatRequest::ToolChoice::kAuto) {
  using namespace superroc::tokenization;
  ChatRequest request({{ChatRole::kUser, "List the work directory."}});
  request.tool_choice = choice;
  request.reasoning.enabled = thinking;
  request.reasoning.budget_tokens = budget;
  request.tools = {
      {.name = "shell",
       .parameters_json =
           R"({"type":"object","properties":{"cmd":{"type":"string"}},)"
           R"("required":["cmd"],"additionalProperties":false})"}};
  return request;
}

// The words that close a thought for the model are neither the user's nor its
// own: a repetition penalty must not hold the reply's "No" back for them.
void TestPenaltyDoesNotSeeTheEnginesWords() {
  // A model that wants to say "No" a little more than "Yes".
  class Answers final : public ThoughtRunner {
  public:
    using ThoughtRunner::ThoughtRunner;
    TextDecodeSelection SelectNext(
        TextRunnerState&,
        superroc::sampling::SamplerState& sampler) const override {
      std::vector<float> row(VocabularySize(), 0.0F);
      row['N'] = 20.0F;
      row['Y'] = 19.5F;
      const auto token = static_cast<TextRunnerToken>(sampler.Sample(row));
      return {.token = token, .piece = Decode(std::span(&token, 1))};
    }
  };
  superroc::tokenization::Lfm2TemplateVariant small;
  small.thinks = true;
  small.generation_opens_think = false;
  const std::string words(superroc::tokenization::kClosedThought);
  superroc::sampling::SamplingConfig sampling;
  sampling.temperature = 0.0F;
  sampling.repeat_penalty = 1.05F;
  for (const auto& tags : {superroc::server::Lfm2ReasoningTags(small),
                           superroc::server::FlintReasoningTags()}) {
    TextRunnerPool pool(std::make_shared<Answers>(tags), 1);
    const auto first = [&](const std::string& prompt) {
      auto request = pool.Acquire(pool.runner().Tokenize(prompt), sampling);
      while (!request.Prefill(64).decode_ready) {
      }
      const auto token = request.SelectNext().token;
      request.Invalidate();
      return static_cast<char>(token);
    };
    Expect(first("Is it?<think>") == 'N', "the model's own choice");
    Expect(first("Is it?<think>" + words + "</think>") == 'N',
           "and behind the thought that the engine closed");
    Expect(first("Is it?<think>" + words + "</think>\n") == 'N',
           "also with a line break behind it");
    Expect(first("Is it?<think>Now</think>") == 'Y',
           "a thought that the client wrote counts");
    Expect(first("Is it?<think>" + words) == 'Y',
           "and so does one that it left open");
    Expect(first("Is it? No.<think>" + words + "</think>") == 'Y',
           "and what stands in front of it");
  }
}

using Initial = superroc::server::TextGenerationBackend::InitialOutputState;
constexpr std::string_view kCall =
    "<tool_call>shell<arg_key>cmd</arg_key><arg_value>ls</arg_value>"
    "</tool_call>";

void TestThinkingControlsHoldWithToolsAndJson() {
  const ThoughtRunner runner(superroc::server::FlintReasoningTags());
  using Choice = ChatRequest::ToolChoice;
  const std::string call(kCall);
  for (const auto choice : {Choice::kAuto, Choice::kRequired}) {
    ThoughtReply off(runner, ShellRequest(false, {}, choice), "",
                     Initial::kAuto);
    Expect(off.Write("<think>") == "<think></think>",
           "thinking off closes the thought that the tool grammar admits");
    Expect(off.Banned("<think>") && off.Write(call) == "<think></think>" + call,
           "the call follows, and no second thought");
    ThoughtReply direct(runner, ShellRequest(false, {}, choice), "",
                        Initial::kAuto);
    Expect(direct.Write(call) == call, "a direct call is not touched");
    ThoughtReply closed(
        runner, ShellRequest(false, {}, choice),
        "<think>" + std::string(superroc::tokenization::kClosedThought) +
            "</think>",
        Initial::kAuto);
    Expect(!closed.sampler().ForcedToken() && closed.Write(call) == call &&
               closed.Banned("<think>") && closed.Banned("</think>"),
           "nor is one behind the thought that the prompt closed");
    ThoughtReply budget(runner, ShellRequest(true, 3, choice), "",
                        Initial::kAuto);
    Expect(budget.Write("<think>abc") == "<think>abc</think>",
           "a budget holds under the tool grammar");
    Expect(budget.Write(call) == "<think>abc</think>" + call,
           "and the call follows");
    ThoughtReply early(runner, ShellRequest(true, 30, choice), "",
                       Initial::kAuto);
    Expect(early.Write("<think>a" + call) == "<think>a" + call,
           "a call ends the thought and nothing is forced into it");
  }
  // Nothing is written into the text of an answer or into the client's data.
  ThoughtReply prose(runner, ShellRequest(false, {}), "", Initial::kAuto);
  Expect(prose.Write("Use the tag") == "Use the tag" &&
             prose.Banned("<think>") &&
             prose.sampler().ReasoningBudgetActive() == false,
         "an answer runs free from its first word");
  // Only the control token is refused: an answer about the tags spells them.
  std::string about = prose.Write(" that opens it, ");
  for (const char letter : std::string("<think>, and ends it, </think>."))
    about = prose.Write({&letter, 1});
  Expect(prose.Banned("</think>") &&
             about ==
                 "Use the tag that opens it, <think>, and ends it, "
                 "</think>.",
         "the tags as words are part of the answer");
  // JSON: the model gets its opener, the client a thought only if it asked.
  ChatRequest json({{superroc::tokenization::ChatRole::kUser, "JSON."}});
  json.response_format = superroc::sampling::JsonConstraint::Object();
  const std::string object = R"({"tag":"a"})";
  for (const std::optional<bool> thinking :
       {std::optional<bool>{false}, std::optional<bool>{}}) {
    json.reasoning.enabled = thinking;
    ThoughtReply closed(runner, json, "", Initial::kAuto);
    Expect(closed.Write("<think>") == "<think></think>" &&
               closed.Write(object) == "<think></think>" + object,
           "a thought that nobody asked for is closed before the JSON");
    ThoughtReply data(runner, json, "", Initial::kAuto);
    Expect(data.Write(object) == object, "JSON at once is not touched");
  }
  json.reasoning.enabled = true;
  ThoughtReply thinks(runner, json, "", Initial::kAuto);
  Expect(thinks.Write("<think>abc</think>" + object) ==
             "<think>abc</think>" + object,
         "a thought that was asked for comes before the JSON");
  json.reasoning.enabled.reset();
  json.reasoning.budget_tokens = 2;
  ThoughtReply counted(runner, json, "", Initial::kAuto);
  Expect(counted.Write("<think>ab") == "<think>ab</think>",
         "a budget asks for one too");
  json.reasoning.enabled = false;
  json.reasoning.budget_tokens.reset();

  // A family that writes its thoughts as blocks anywhere in the reply gets no
  // end forced into data that looks like one.
  auto blocks = superroc::server::FlintReasoningTags();
  blocks.leading_only = false;
  const ThoughtRunner anywhere(blocks, ThoughtRunner::Format::kQwen);
  ThoughtReply quoted(anywhere, json, "", Initial::kContent);
  Expect(quoted.Write(R"({"tag":"<think>"})") == R"({"tag":"<think>"})",
         "a tag inside a JSON string is the client's data");
}

// Inkling 2 writes its thoughts, its calls and its answer as messages.
void TestThinkingControlsOfMessages() {
  class MessageRunner final : public ThoughtRunner {
  public:
    MessageRunner() : ThoughtRunner(Tags(), ThoughtRunner::Format::kQwen) {}
    bool InklingBlockParse() const override { return true; }
    bool ThinkingOffNeedsBudget(const ChatRequest& request) const override {
      return !request.reasoning.enabled.value_or(true);
    }
    Initial InitialOutputState(const ChatRequest&) const override {
      return Initial::kContent;
    }

  private:
    static ReasoningTags Tags() {
      superroc::core::ModelConfig config;
      config.inkling2 = true;
      return superroc::server::QwenChassisReasoningTags(config, nullptr, false);
    }
  };
  const MessageRunner runner;
  using Choice = ChatRequest::ToolChoice;
  const std::string head = "<|message_model|>";
  const std::string opens = head + "<|content_thinking|>";
  const std::string end = "<|end_message|>";
  const std::string call =
      "shell<|content_invoke_tool_json|>"
      R"({"name":"shell","args":{"cmd":"ls"}})" +
      end;
  const auto refuses = [](ThoughtReply& reply, std::string_view text) {
    try {
      reply.Write(text);
    } catch (const std::exception&) {
      return true;
    }
    return false;
  };
  // A required call is held from the first token on.
  for (const std::optional<bool> thinking :
       {std::optional<bool>{false}, std::optional<bool>{true}}) {
    ThoughtReply direct(runner, ShellRequest(thinking, {}, Choice::kRequired),
                        "", Initial::kContent);
    Expect(direct.Write(head + call) == head + call,
           "a required call is not touched");
    ThoughtReply words(runner, ShellRequest(thinking, {}, Choice::kRequired),
                       "", Initial::kContent);
    Expect(refuses(words, head + "<|content_text|>"),
           "words in the place of a required call are refused");
  }
  ThoughtReply off(runner, ShellRequest(false, {}, Choice::kRequired), "",
                   Initial::kContent);
  Expect(off.Write(opens) == opens + end + head,
         "thinking off closes the thought before a required call");
  Expect(off.Banned("<|content_thinking|>") &&
             off.Write(call) == opens + end + head + call,
         "and the call follows");
  // The tag of a thought inside an argument is the client's data.
  const std::string quotes =
      head +
      "shell<|content_invoke_tool_json|>"
      R"({"name":"shell","args":{"cmd":"echo <|content_thinking|>abcd"}})" +
      end;
  for (const std::optional<std::size_t> limit :
       {std::optional<std::size_t>{}, std::optional<std::size_t>{3}}) {
    ThoughtReply data(runner,
                      ShellRequest(limit.has_value(), limit, Choice::kRequired),
                      "", Initial::kContent);
    Expect(data.Write(quotes) == quotes, "a quoted tag opens no thought");
  }
  ThoughtReply budget(runner, ShellRequest(true, 3, Choice::kRequired), "",
                      Initial::kContent);
  Expect(budget.Write(opens + "abc") == opens + "abc" + end + head &&
             budget.Write(call) == opens + "abc" + end + head + call,
         "a budget holds before a required call");
  ChatRequest untouched = ShellRequest(false, {});
  superroc::sampling::SamplingConfig sampling;
  Expect(
      !superroc::server::ConstrainChatRequest(untouched, runner, &sampling) &&
          !sampling.constraint,
      "a reply that may call or not stays free");
  // JSON: at once, unless the client asked for a thought.
  ChatRequest json({{superroc::tokenization::ChatRole::kUser, "JSON."}});
  json.response_format = superroc::sampling::JsonConstraint::Object();
  const std::string object = R"({"tag":"a"})";
  ThoughtReply bare(runner, json, "", Initial::kContent);
  Expect(bare.Write(object) == object, "JSON from the first token");
  json.reasoning.enabled = true;
  ThoughtReply thinks(runner, json, "", Initial::kContent);
  const std::string reply =
      opens + "abc" + end + head + "<|content_text|>" + object;
  Expect(thinks.Write(reply) == reply, "a thought and then the JSON");
  json.reasoning.budget_tokens = 2;
  ThoughtReply counted(runner, json, "", Initial::kContent);
  Expect(counted.Write(opens + "ab") == opens + "ab" + end + head,
         "a budget cuts the thought before the JSON");
  // JSON or a call: the model writes its own calls. It thinks before them when
  // the request, or a default of the server, says so, and not by itself.
  for (const std::optional<bool> thinking :
       {std::optional<bool>{}, std::optional<bool>{false}}) {
    auto either = ShellRequest(thinking, {});
    either.response_format = superroc::sampling::JsonConstraint::Object();
    ThoughtReply calls(runner, either, "", Initial::kContent);
    Expect(calls.Write(head + call) == head + call,
           "a call where the answer would be JSON");
    ThoughtReply unasked(runner, either, "", Initial::kContent);
    Expect(unasked.Write(opens) == opens + end + head &&
               unasked.Write("<|content_text|>" + object) ==
                   opens + end + head + "<|content_text|>" + object,
           "a thought that nobody asked for is closed as it opens");
  }
  for (auto asked : {ShellRequest(true, {}), ShellRequest({}, 9)}) {
    asked.response_format = superroc::sampling::JsonConstraint::Object();
    ThoughtReply thought(runner, asked, "", Initial::kContent);
    Expect(thought.Write(reply) == reply, "a thought that was asked for stays");
  }
  // The end of a thought in ordinary letters ends it for the budget as well.
  std::string spelled = "ab<";
  const std::string rest = "|end_message|>";
  ThoughtReply letters(runner, ShellRequest(true, 30, Choice::kRequired), "",
                       Initial::kContent);
  letters.Write(opens + spelled);
  for (const char letter : rest)
    letters.Write(std::string_view(&letter, 1));
  Expect(letters.Write(head + call) == opens + spelled + rest + head + call,
         "nothing is forced into the call behind it");
  // An optional argument may stand where the sorted schema of the prompt has
  // it, at every level.
  auto read = ShellRequest(false, {}, Choice::kRequired);
  read.tools = {
      {.name = "read",
       .parameters_json =
           R"({"type":"object","properties":{"path":{"type":"string"},)"
           R"("offset":{"type":"integer"},"limit":{"type":"integer"},)"
           R"("in":{"type":"object","properties":{"z":{"type":"integer"},)"
           R"("a":{"type":"integer"}}}},"required":["path"]})"}};
  const std::string sorted =
      head +
      "read<|content_invoke_tool_json|>"
      R"({"name":"read","args":{"in":{"a":1,"z":2},"limit":50,"offset":100,)"
      R"("path":"a"}})" +
      end;
  ThoughtReply arguments(runner, read, "", Initial::kContent);
  Expect(arguments.Write(sorted) == sorted,
         "arguments in the order the prompt shows");
}

void TestThinkingControlsOnLaterTurns() {
  const ThoughtRunner runner(superroc::server::NemoChonkReasoningTags(),
                             ThoughtRunner::Format::kQwen);
  using superroc::tokenization::ChatRole;
  ChatRequest request({{ChatRole::kUser, "And 1003?"}});
  const std::string history = "Q[THINK]a long old thought[/THINK]No.And 1003?";
  for (const std::string& prompt : {std::string("Q"), history}) {
    request.reasoning.enabled.reset();
    request.reasoning.budget_tokens = 4;
    ThoughtReply budget(runner, request, prompt, Initial::kContent);
    Expect(budget.Write("\n[THINK]abcd") == "\n[THINK]abcd[/THINK]",
           "a budget counts the thought of this turn");
    ThoughtReply answer(runner, request, prompt, Initial::kContent);
    Expect(answer.Write("It is not prime.") == "It is not prime.",
           "a reply without a thought gets no end forced into it");
    request.reasoning.budget_tokens = 0;
    ThoughtReply zero(runner, request, prompt, Initial::kContent);
    Expect(zero.Write("[THINK]") == "[THINK][/THINK]" &&
               zero.Write("No.") == "[THINK][/THINK]No.",
           "a budget of zero closes the thought the model opens");
    request.reasoning.enabled = false;
    request.reasoning.budget_tokens.reset();
    ThoughtReply off(runner, request, prompt + "[THINK][/THINK]",
                     Initial::kContent);
    Expect(off.Write("[THINK]") == "[THINK][/THINK]",
           "thinking off holds although the prompt asked for it already");
  }
}

// Gemma 4 opens a channel of its own, except behind a tool result, where the
// template opened it already.
void TestThinkingControlsOfAChannelHeader() {
  class ChannelRunner final : public ThoughtRunner {
  public:
    ChannelRunner()
        : ThoughtRunner(superroc::server::Gemma4ReasoningTags(),
                        Format::kQwen) {}
    superroc::MakerModel Maker() const override {
      return superroc::MakerModel::kGemma4;
    }
  };
  const ChannelRunner runner;
  using superroc::tokenization::ChatRole;
  const std::string open = "<|channel>thought\n";
  const std::string earlier = open + "old<channel|>No.";
  ChatRequest turn({{ChatRole::kUser, "Umbrella?"}});
  ChatRequest result({{ChatRole::kUser, "Umbrella?"},
                      {ChatRole::kAssistant, ""},
                      {ChatRole::kTool, "rain"}});
  const auto reply = [&](const ChatRequest& request, std::string prompt) {
    return ThoughtReply(runner, request, prompt,
                        superroc::server::Gemma4InitialOutputState(request));
  };
  for (auto* request : {&turn, &result}) {
    Expect(superroc::server::Gemma4InitialOutputState(*request) ==
               Initial::kContent,
           "the template does not think unless it is told to");
    auto silent = reply(*request, earlier);
    Expect(silent.Write(open) == open + "<channel|>" &&
               silent.Write("Yes.") == open + "<channel|>Yes.",
           "so a thought that nobody asked for is closed as it opens");
    auto plain = reply(*request, earlier);
    Expect(plain.Write("Yes.") == "Yes." &&
               !plain.sampler().ReasoningBudgetActive(),
           "and an answer runs free from its first word");
    request->reasoning.enabled = true;
    request->reasoning.budget_tokens = 2;
  }
  Expect(superroc::server::Gemma4InitialOutputState(turn) == Initial::kAuto,
         "the model decides whether a turn starts with a thought");
  auto own = reply(turn, earlier);
  Expect(own.Write(open + "ab") == open + "ab<channel|>" &&
             own.Banned("<|channel>"),
         "the header of the thought is not counted");
  auto answer = reply(turn, earlier);
  Expect(answer.Write("Yes, take one.") == "Yes, take one.",
         "an answer without a thought is not cut");

  Expect(
      superroc::server::Gemma4InitialOutputState(result) == Initial::kReasoning,
      "behind a tool result the prompt leaves the thought open");
  auto opened = reply(result, earlier + open);
  Expect(opened.Write("ab") == "ab<channel|>" && opened.Banned("<|channel>") &&
             opened.Write("Yes.") == "ab<channel|>Yes.",
         "it is counted from the start and is the last one");

  result.reasoning.enabled = false;
  result.reasoning.budget_tokens.reset();
  auto off = reply(result, earlier);
  Expect(off.Write(open) == open + "<channel|>",
         "thinking off closes the thought behind its whole header");

  // A family whose messages name their recipient in ordinary text: with tools
  // the end leaves the choice of the next one to the model.
  class Recipients final : public ThoughtRunner {
  public:
    Recipients()
        : ThoughtRunner({.start = " to=self<|content_text|>",
                         .forced_end = "<|end_message|><|message_model|>"
                                       " to=user<|content_text|>",
                         .ends = {"<|end_message|>"},
                         .model_opens = true,
                         .opener_is_tag = false,
                         .message_start = "<|message_model|>"},
                        Format::kQwen) {}
    bool UnconstrainedNativeTools() const override { return true; }
    std::string ReasoningForcedEnd(const ChatRequest& request) const override {
      return request.tools.empty() ? ThoughtRunner::ReasoningForcedEnd(request)
                                   : "<|end_message|><|message_model|>";
    }
  };
  const Recipients recipients;
  const std::string thought = " to=self<|content_text|>ab";
  const std::string next = "<|end_message|><|message_model|>";
  const std::string user = " to=user<|content_text|>";
  auto plain = ShellRequest(true, 2);
  plain.tools.clear();
  ThoughtReply to_user(recipients, plain, "", Initial::kReasoning);
  Expect(to_user.Write(thought) == thought + next + user,
         "without tools the answer follows");
  to_user.Write("mail(to = sel");
  Expect(!to_user.sampler().IsBanned('f') &&
             !to_user.sampler().ReasoningBanActive(),
         "the words of a header are free in the text of the answer");
  to_user.Write("f)<|message_model|> to=sel");
  Expect(!to_user.sampler().IsBanned('f'),
         "also behind a quoted start of a message: the text goes on until the "
         "message ends");
  to_user.Write(next + " to=sel");
  Expect(to_user.sampler().IsBanned('f'), "and refused in the next header");
  // Thinking off as a budget of nothing: the prompt opens the answer.
  plain.reasoning.budget_tokens = 0;
  ThoughtReply opened_answer(recipients, plain,
                             "<|message_model|>" + user + "Mail?" + next + user,
                             Initial::kContent);
  opened_answer.Write("mail(to=sel");
  Expect(!opened_answer.sampler().IsBanned('f'),
         "also where the prompt wrote the header");
  ThoughtReply opened_header(recipients, plain,
                             "<|message_model|>" + user + "Mail?" + next,
                             Initial::kContent);
  opened_header.Write(" to=sel");
  Expect(opened_header.sampler().IsBanned('f'), "but not where it did not");

  ThoughtReply chooses(recipients, ShellRequest(true, 2), "",
                       Initial::kReasoning);
  Expect(chooses.Write(thought) == thought + next,
         "with tools the model names the recipient");
  chooses.Write(" to=se");
  Expect(!chooses.sampler().IsBanned('l'), "a word may start like it");
  chooses.Write("l");
  Expect(chooses.sampler().IsBanned('f'), "any but itself");
  chooses.Write("l<|content_text|>(to=sel");
  Expect(!chooses.sampler().IsBanned('f'), "and the call goes on");

  // The name of an offered tool may begin with the word for the model itself.
  auto request = ShellRequest(true, 2);
  request.tools.front().name = "self_check";
  ThoughtReply named(recipients, request, "", Initial::kReasoning);
  named.Write(thought);
  named.Write(" to=sel");
  Expect(!named.sampler().IsBanned('f'), "its name can be written");
  named.Write("f");
  Expect(named.Banned("<|content_text|>"), "the end of the header decides");
  Expect(named.Write("_check<|content_text|>{}") ==
             thought + next + " to=self_check<|content_text|>{}",
         "and the tool is called");
}

// With tools the grammar knows where the thought ends: at a call the model
// opens, however many tokens that takes, and not at one it only quotes.
void TestThinkingBudgetFollowsTheGrammar() {
  using Format = ThoughtRunner::Format;
  const TextModelRunner::ReasoningTags tags{
      .start = "<think>",
      .forced_end = "</think>",
      .ends = {"</think>", "<tool_call>"}};
  const auto request = ShellRequest(true, 24);
  const ThoughtRunner qwen(tags, Format::kQwen);
  ThoughtReply quoted(qwen, request, "<think>", Initial::kReasoning);
  Expect(quoted.Write("The tag `<tool_call>` opens a call.") ==
             "The tag `<tool_call>` opens a call</think>.",
         "a tag the thought only quotes does not stop the count");

  // The budget runs out in the middle of the call's header, and again in its
  // argument: neither gets an end forced into it.
  const std::string call =
      "<tool_call>\n<function=shell>\n<parameter=cmd>\n"
      "ls -la /work\n</parameter>\n</function>\n</tool_call>";
  for (const std::string& thought :
       {std::string(20, 'a'), std::string(3, 'a')}) {
    ThoughtReply reply(qwen, request, "<think>", Initial::kReasoning);
    Expect(reply.Write(thought + call) == thought + call,
           "a call without the thought's own end is not cut");
  }

  // This family's call opens with ordinary text, no control token.
  const ThoughtRunner spelled({.start = "<think>",
                               .forced_end = "\n</think>\n\n",
                               .ends = {"</think>"}},
                              Format::kMiniCpm5);
  const std::string function =
      "plan<function name=\"shell\"><param name=\"cmd\">ls -la /work</param>"
      "</function>";
  ThoughtReply direct(spelled, request, "<think>", Initial::kReasoning);
  Expect(direct.Write(function) == function,
         "nor one that no control token opens");
  ThoughtReply spent(spelled, request, "<think>", Initial::kReasoning);
  Expect(spent.Write(std::string(23, 'a')) ==
             std::string(23, 'a') + "\n</think>\n\n",
         "the forced end is written to its last byte");
}

void TestThoughtEndsAndCloseMessage() {
  auto tags = superroc::server::FlintReasoningTags();
  tags.model_opens = false;
  tags.leading_only = false;
  const ThoughtRunner prompted(tags, ThoughtRunner::Format::kQwen);
  using superroc::tokenization::ChatRole;
  ChatRequest request({{ChatRole::kUser, "Quote the tag."}});
  request.reasoning.budget_tokens = 4;
  ThoughtReply plain(prompted, request, "<think>", Initial::kReasoning);
  Expect(plain.Write("a<tool_call>bc") == "a<tool_call>bc</think>",
         "without tools a call tag is a word of the thought like any other");
  request.tools = ShellRequest({}, {}).tools;
  request.tool_choice = ChatRequest::ToolChoice::kNone;
  ThoughtReply none(prompted, request, "<think>", Initial::kReasoning);
  Expect(none.Write("a<tool_call>bc") == "a<tool_call>bc</think>",
         "the same with tool_choice none");

  // Words in front of the end: the request's, else the family's. They count
  // inside the budget, one token a letter here.
  auto family = superroc::server::FlintReasoningTags();
  family.close_message = "Enough.";
  const ThoughtRunner runner(family);
  const auto closes = [&](std::optional<std::string> words, std::size_t budget,
                          const std::string& text) {
    request = ChatRequest({{ChatRole::kUser, "Say hello."}});
    request.reasoning.budget_tokens = budget;
    request.reasoning.close_message = std::move(words);
    ThoughtReply reply(runner, request, "", Initial::kAuto);
    return reply.Write("<think>" + text).substr(7);
  };
  Expect(closes({}, 16, "abcdefgh") == "abcdefgh Enough.</think>" &&
             closes("bye.", 16, "abcdefghijk") == "abcdefghijk bye.</think>",
         "the thought and the words are as long as the budget");
  const std::string wide = "abcdefg" + std::string(17, ' ');
  Expect(closes({}, 16, "abcdefg h") == "abcdefg h Enough.</think>",
         "a limit that falls behind white space waits for the next word");
  Expect(closes({}, 16, wide) == wide + "Enough.</think>" &&
             closes("\nbye.", 16, "abcdefghijk") == "abcdefghijk\nbye.</think>",
         "one white space stands in front of the words");
  Expect(closes({}, 9, "a") == "a Enough.</think>" &&
             closes({}, 8, "abcdefgh") == "abcdefgh</think>",
         "words that leave no room for a thought are left out");
  Expect(
      closes("", 16, std::string(16, 'a')) == std::string(16, 'a') + "</think>",
      "an empty message switches the family's off");
  Expect(closes({}, 0, "") == "</think>", "nor has an empty thought");
  Expect(closes({}, 16, "abc</think>") == "abc</think>",
         "nor one that the model ends itself");
  request.reasoning.enabled = false;
  ThoughtReply off(runner, request, "", Initial::kAuto);
  Expect(off.Write("<think>") == "<think></think>",
         "thinking off writes no message");

  // A cut thought ends on a line of its own; one that never began is empty.
  auto lines = superroc::server::FlintReasoningTags();
  lines.forced_end = "\n</think>";
  const ThoughtRunner broken(lines);
  request = ChatRequest({{ChatRole::kUser, "Say hello."}});
  request.reasoning.enabled = false;
  ThoughtReply empty(broken, request, "", Initial::kAuto);
  Expect(empty.Write("<think>") == "<think></think>",
         "thinking off leaves no line break as reasoning");
  request.reasoning.enabled = true;
  request.reasoning.budget_tokens = 2;
  ThoughtReply cut(broken, request, "", Initial::kAuto);
  Expect(cut.Write("<think>a") == "<think>a\n</think>",
         "a budget cuts on a line of its own, which it counts");

  // Tags that are plain text here: no budget, and a line in the log.
  const ThoughtRunner foreign(
      {.start = "<reason>", .forced_end = "</reason>", .ends = {"</reason>"}});
  Expect(foreign.BuildReasoningBudget(4, {}) == nullptr,
         "tags without control tokens build no budget");
  // Only the natural end has to be one token.
  auto more = superroc::server::FlintReasoningTags();
  more.ends = {"</think>", "<|other|>"};
  const auto budget = ThoughtRunner(more).BuildReasoningBudget(4, {});
  Expect(budget && budget->ends ==
                       std::vector<TextRunnerToken>{
                           ThoughtRunner::Control("</think>")},
         "a call opener of several tokens does not cost the family its budget");
}

// The answer watch closes a thought as the loop guard does: the words of the
// close message, then the tag, and the reply behind it is free.
void TestAnswerWatchOfAFamily() {
  auto tags = superroc::server::FlintReasoningTags();
  tags.close_message = "Done.";
  const ThoughtRunner runner(tags);
  const auto guard = runner.BuildReasoningLoopGuard(
      {}, {}, {.message = tags.close_message}, {.times = 2, .gap = 4});
  Expect(guard && guard->repeats == 0 && guard->answer.times == 2 &&
             guard->texts && guard->texts->size() == runner.VocabularySize(),
         "the watch stands without a loop guard and knows the vocabulary");
  Expect(runner.BuildReasoningLoopGuard({}, {}, {.message = tags.close_message},
                                        {.times = 3, .gap = 0})
                 ->texts == guard->texts,
         "all requests share one table of texts");
  superroc::sampling::SamplingConfig sampling;
  sampling.reasoning_loop_guard = guard;
  sampling.Validate();
  // What the reply holds once the model wrote `text`, or once the watch ended
  // the thought.
  const auto write = [&](std::string_view text) {
    superroc::sampling::SamplerState sampler(sampling);
    std::string reply;
    for (const auto token : runner.Tokenize(text)) {
      sampler.Accept(token);
      reply += runner.Decode(std::span(&token, 1));
      while (const auto forced = sampler.ForcedToken()) {
        sampler.Accept(*forced);
        reply += runner.Decode(std::span(&*forced, 1));
      }
      if (sampler.AnswerWatchFired())
        break;
    }
    return reply;
  };
  Expect(write("<think>so B. thus B. so B.") ==
             "<think>so B. thus B. Done.</think>",
         "it closes the thought with the family's words");
  constexpr std::string_view kAnswers =
      "<think>so B.</think>so B. thus B. so B.";
  Expect(write(kAnswers) == kAnswers, "only the thought is read");
}

// "Off" has no effect on a model whose maker has none: nothing in the sampler
// closes its thought, unless the operator forces it. A limit above 0 is the
// client's own and does.
void TestOffLeavesTheThoughtAlone() {
  class MakerRunner final : public ThoughtRunner {
  public:
    explicit MakerRunner(superroc::MakerModel maker)
        : ThoughtRunner(superroc::server::FlintReasoningTags()),
          maker_(maker) {}
    superroc::MakerModel Maker() const override { return maker_; }

  private:
    superroc::MakerModel maker_;
  };
  using superroc::MakerModel;
  const auto closes = [](MakerModel model, superroc::ReasoningOptions wish) {
    superroc::ReasoningOptions server;
    server.maker = &superroc::MakerProfileOf(model);
    superroc::ApplyReasoningDefaults(server, &wish);
    const MakerRunner runner(model);
    ChatRequest request({{superroc::tokenization::ChatRole::kUser, "Hello"}});
    request.reasoning = wish;
    superroc::sampling::SamplingConfig config;
    superroc::server::ArmReasoningControls(runner, request, Initial::kAuto, {},
                                           &config);
    return config.reasoning_budget != nullptr;
  };
  setenv("SUPERROC_FORCE_THINK_OFF", "0", 1);
  for (const auto model :
       {MakerModel::kFlint, MakerModel::kInkling2, MakerModel::kNemoChonk,
        MakerModel::kGlimmer1, MakerModel::kGlimmer15, MakerModel::kLfm25}) {
    const std::string name(superroc::MakerProfileOf(model).name);
    Expect(!closes(model, {.enabled = false}) &&
               !closes(model, {.budget_tokens = 0}) && !closes(model, {}),
           name + ": off closes nothing");
    Expect(closes(model, {.budget_tokens = 50}) &&
               closes(model, {.enabled = false, .budget_tokens = 50}),
           name + ": a limit above 0 still ends the thought");
    setenv("SUPERROC_FORCE_THINK_OFF", "1", 1);
    Expect(closes(model, {.enabled = false}) &&
               closes(model, {.budget_tokens = 0}) && !closes(model, {}),
           name + ": forced off closes the thought");
    setenv("SUPERROC_FORCE_THINK_OFF", "0", 1);
  }
  Expect(closes(MakerModel::kGemma4, {.enabled = false}),
         "Gemma 4 has an off, and it holds");
}

// A model without an off thinks before a required format as well, unless its
// grammar has no place for the thought. Forced off, the format begins again.
void TestAlwaysThinksBeforeAFormat() {
  using superroc::MakerModel;
  class FormatRunner final : public ThoughtRunner {
  public:
    FormatRunner(MakerModel maker, ReasoningTags tags, bool blocks = false,
                 bool holds = true)
        : ThoughtRunner(std::move(tags),
                        blocks ? Format::kQwen : Format::kFlint),
          maker_(maker),
          blocks_(blocks),
          holds_(holds) {}
    MakerModel Maker() const override { return maker_; }
    bool InklingBlockParse() const override { return blocks_; }
    bool FormatHoldsThought() const override { return holds_; }
    Initial InitialOutputState(const ChatRequest&) const override {
      return blocks_ ? Initial::kContent : Initial::kAuto;
    }

  private:
    MakerModel maker_;
    bool blocks_;
    bool holds_;
  };
  const auto flint = superroc::server::FlintReasoningTags();
  ChatRequest json({{superroc::tokenization::ChatRole::kUser, "JSON."}});
  json.response_format = superroc::sampling::JsonConstraint::Object();
  const std::string object = R"({"tag":"a"})";
  setenv("SUPERROC_FORCE_THINK_OFF", "0", 1);

  const FormatRunner always(MakerModel::kFlint, flint);
  Expect(!always.FormatStartsReply(json), "Flint may think first");
  ThoughtReply thinks(always, json, "", Initial::kAuto);
  Expect(thinks.Write("<think>abc</think>" + object) ==
             "<think>abc</think>" + object,
         "its thought stays and the JSON follows");
  ThoughtReply at_once(always, json, "", Initial::kAuto);
  Expect(at_once.Write(object) == object, "it may also start with the JSON");
  json.reasoning.budget_tokens = 2;
  ThoughtReply limited(always, json, "", Initial::kAuto);
  Expect(limited.Write("<think>ab") == "<think>ab</think>",
         "a limit leaves room for the JSON");
  json.reasoning.budget_tokens.reset();

  superroc::core::ModelConfig config;
  config.inkling2 = true;
  const FormatRunner messages(
      MakerModel::kInkling2,
      superroc::server::QwenChassisReasoningTags(config, nullptr, false), true);
  const std::string head = "<|message_model|>";
  const std::string reply = head + "<|content_thinking|>abc<|end_message|>" +
                            head + "<|content_text|>" + object;
  Expect(!messages.FormatStartsReply(json), "Inkling 2 thinks first");
  ThoughtReply blocks(messages, json, "", Initial::kContent);
  Expect(blocks.Write(reply) == reply, "a thought message, then the JSON");
  auto tools = ShellRequest({}, {});
  tools.response_format = json.response_format;
  Expect(!messages.FormatStartsReply(tools), "also with tools beside it");
  ThoughtReply either(messages, tools, "", Initial::kContent);
  Expect(either.Write(reply) == reply, "a thought message, then the answer");

  const FormatRunner no_place(MakerModel::kNemoChonk, flint, false, false);
  const FormatRunner has_off(MakerModel::kGemma4, flint);
  Expect(no_place.FormatStartsReply(json) && has_off.FormatStartsReply(json),
         "without a place in the grammar, or with an off, the JSON is first");
  setenv("SUPERROC_FORCE_THINK_OFF", "1", 1);
  Expect(always.FormatStartsReply(json) && messages.FormatStartsReply(json),
         "forced off, the JSON is first");
  setenv("SUPERROC_FORCE_THINK_OFF", "0", 1);
}

class ExactThoughtRunner final : public ThoughtRunner {
public:
  using ThoughtRunner::ThoughtRunner;
  TextRunnerDescriptor Descriptor() const override {
    auto descriptor = ThoughtRunner::Descriptor();
    descriptor.capabilities.incremental_text_is_exact = true;
    return descriptor;
  }
};

// A thought about chat formats names its own end. Quoted, that ends nothing:
// not the budget and not the thought of the grammar.
void TestQuotedThoughtEnd() {
  using superroc::tokenization::ChatRole;
  const ExactThoughtRunner qwen(superroc::server::QwenReasoningTags(),
                                ThoughtRunner::Format::kQwen);
  const ExactThoughtRunner flint(superroc::server::FlintReasoningTags());
  const ThoughtRunner loose(superroc::server::QwenReasoningTags(),
                            ThoughtRunner::Format::kQwen);
  const auto tags = [](const ThoughtRunner& runner,
                       const ChatRequest& request) {
    superroc::sampling::SamplingConfig config;
    superroc::server::ArmReasoningControls(runner, request, Initial::kReasoning,
                                           {}, &config);
    return config.thought_tags;
  };
  ChatRequest request({{ChatRole::kUser, "What is the tag for?"}});
  Expect(tags(qwen, request) && tags(qwen, request)->end == "</think>" &&
             tags(qwen, request) == tags(qwen, request),
         "a Qwen thought may quote its end");
  Expect(tags(flint, request) && !tags(flint, request)->quotes_end &&
             tags(flint, request)->model_opens &&
             tags(flint, request)->calls == tags(qwen, request)->calls &&
             tags(qwen, request)->calls.size() == 1,
         "a forced end without a line of its own could be taken for a quote, "
         "but a thought may show a call");
  Expect(!tags(loose, request), "the text of the reply has to be exact");
  request.reasoning.budget_tokens = 200;
  {
    ThoughtReply reply(qwen, request, "<think>\n", Initial::kReasoning);
    reply.Write("The tag `</think>` ends it, as in \"a</think>b\". Good.");
    Expect(reply.sampler().ReasoningBudgetActive(),
           "a quoted end leaves the budget running");
    reply.Write("\n</think>\n\nIt ends a thought.");
    Expect(!reply.sampler().ReasoningBudgetActive(), "the real end ends it");
  }
  {
    ThoughtReply reply(qwen, request, "<think>\n", Initial::kReasoning);
    std::string count;
    for (int i = 0; count.size() < 300; ++i)
      count += std::to_string(i) + "x";
    const auto text = reply.Write("The tag `</think>` " + count);
    Expect(text.find("\n</think>") != std::string::npos &&
               reply.sampler().ReasoningBudgetFired() &&
               !reply.sampler().ReasoningBudgetActive(),
           "a spent budget ends the thought behind a quoted end as well");
  }
  // Without any limit a thought that only repeats itself ends all the same.
  request.reasoning.budget_tokens.reset();
  {
    ThoughtReply reply(qwen, request, "<think>\n", Initial::kReasoning);
    const auto text = reply.Write("Good." + std::string(300, 'x'));
    Expect(reply.sampler().LoopGuardFired() &&
               text.find("x\n</think>x") != std::string::npos,
           "a looping thought ends by itself");
    ThoughtReply line(qwen, request, "<think>\n", Initial::kReasoning);
    line.Write("Good." + std::string(300, '-'));
    Expect(!line.sampler().LoopGuardFired(), "a drawn line is no loop");
  }
  request.reasoning.budget_tokens = 200;
  // A required call has to follow the thought at once: prose behind a quoted
  // end shows that the grammar is still in the thought.
  request.tools = {{.name = "look",
                    .description = "Looks",
                    .parameters_json = R"({"type":"object","properties":{}})"}};
  request.tool_choice = ChatRequest::ToolChoice::kRequired;
  ThoughtReply reply(qwen, request, "<think>\n", Initial::kReasoning);
  reply.Write("The tag `</think>` ends it. I look.\n</think>\n\n<tool_call>");
  Expect(!reply.sampler().ReasoningBudgetActive(),
         "the grammar follows the thought to its real end");
  // A spent budget cuts the thought where it is, also inside a string of code:
  // that is no quote, and the call follows.
  ThoughtReply cut(qwen, request, "<think>\n", Initial::kReasoning);
  cut.Write("```python\nprint(\"");
  for (int i = 0; i < 400 && cut.sampler().ReasoningBudgetActive(); ++i)
    cut.Write(std::string(1, static_cast<char>('a' + (i * i / 7) % 23)));
  Expect(
      cut.sampler().ReasoningBudgetFired() &&
          cut.Write("\n\n<tool_call>").ends_with("\n</think>\n\n<tool_call>"),
      "a cut thought ends, and its grammar with it");
}

// A thought that shows how a call looks spells the tag. Only the one token that
// the model opens its calls with ends the thought.
void TestThoughtShowsACall() {
  const ExactThoughtRunner qwen(superroc::server::QwenReasoningTags(),
                                ThoughtRunner::Format::kQwen);
  const ExactThoughtRunner flint(superroc::server::FlintReasoningTags());
  const auto request = ShellRequest(true, 400);
  for (const auto* runner : {&qwen, &flint}) {
    const bool opens = runner == &flint;
    const std::string_view prompt = opens ? "" : "<think>\n";
    const auto initial = opens ? Initial::kAuto : Initial::kReasoning;
    for (const bool call : {false, true}) {
      ThoughtReply reply(*runner, request, prompt, initial);
      if (opens)
        reply.Write("<think>");
      reply.Write("It looks like this:\n");
      for (const char c : std::string_view("<tool_call>"))
        reply.Write(std::string(1, c));
      reply.Write("shell, with a command. ");
      Expect(reply.sampler().ReasoningBudgetActive(),
             "a call that is only shown does not end the thought");
      if (call)
        reply.Write(opens ? "I look.\n<tool_call>shell"
                          : "I look.\n<tool_call>\n<function=shell>");
      else
        reply.Write("So I say that.\n</think>\n\nIt has tags.");
      Expect(!reply.sampler().ReasoningBudgetActive(),
             std::string(call ? "a real call" : "its own end") +
                 " ends a thought that showed a call: " + reply.Write(""));
    }
  }
}

// A family without a grammar for its calls begins the call that a client
// requires in the prompt; the model has only to go on.
void TestForcedCallOpening() {
  using superroc::tokenization::ChatRole;
  class CallRunner final : public ThoughtRunner {
  public:
    using ThoughtRunner::ThoughtRunner;
    ForcedCall ForcedCallOpening(const ChatRequest& request) const override {
      return {.control = "<tool_call>",
              .text = request.tools.size() == 1
                          ? "call:" + request.tools.front().name + "{"
                          : "call:"};
    }
  };
  const CallRunner runner(superroc::server::Gemma4ReasoningTags());
  const ThoughtRunner plain(superroc::server::Gemma4ReasoningTags());
  ChatRequest request({{ChatRole::kUser, "What should I do tonight?"}});
  request.tools = {{.name = "book", .description = "Books"}};
  request.tool_choice = ChatRequest::ToolChoice::kRequired;
  const auto write = [&](const ThoughtRunner& by, Initial initial) {
    auto prompt = runner.Tokenize("Hi.");
    const auto text =
        superroc::server::WriteForcedCall(by, request, initial, &prompt);
    Expect(prompt == runner.Tokenize("Hi." + text),
           "the prompt ends with what the reader sees first");
    return text;
  };
  Expect(write(runner, Initial::kContent) == "<tool_call>call:book{",
         "the only tool is named");
  Expect(write(runner, Initial::kReasoning).empty(),
         "a model that thinks first is left alone");
  Expect(write(plain, Initial::kContent).empty(),
         "other families have a grammar");
  request.tools.push_back({.name = "cook", .description = "Cooks"});
  Expect(write(runner, Initial::kContent) == "<tool_call>call:",
         "among several tools the model chooses");
  request.tool_choice = ChatRequest::ToolChoice::kAuto;
  Expect(write(runner, Initial::kContent).empty(), "a free choice stays free");
}

void TestRequestDecider() {
  using superroc::ReasoningDecider;
  using superroc::tokenization::ChatRole;
  const ThoughtRunner runner(superroc::server::FlintReasoningTags());
  const auto arm = [&](const ChatRequest& request) {
    superroc::sampling::SamplingConfig config;
    superroc::server::ArmReasoningControls(runner, request, Initial::kReasoning,
                                           {}, &config);
    config.Validate();
    return config;
  };
  ChatRequest request(
      {{ChatRole::kSystem, "Choose one."},
       {ChatRole::kUser, "Which?\nA. red\nB. blue\nAnswer: <letter>"}});
  // Where the decider stays out, the server's own guard is the only one.
  const auto own = [&] {
    const auto guard = arm(request).reasoning_loop_guard;
    return guard && guard->least_tokens == 128 && guard->answer.times == 0 &&
           guard->answer.decider == ReasoningDecider::kOff;
  };
  Expect(own(), "the decider defaults to off");
  request.reasoning.decider = ReasoningDecider::kClose;
  request.reasoning.close_message = "Done.";
  auto active = arm(request);
  const auto& guard = active.reasoning_loop_guard;
  Expect(guard && guard->answer.choices == 2 && guard->texts &&
             guard->repeats == 0,
         "choice closure needs the classifier only");
  superroc::sampling::SamplerState state(active);
  const auto statement = "Answer: B." + std::string(200, ' ');
  for (const auto token :
       runner.Tokenize("<think>" + statement + statement + statement)) {
    state.Accept(token);
    if (state.ForcedToken())
      break;
  }
  std::string closing;
  while (const auto next = state.ForcedToken()) {
    closing += runner.Decode(std::span(&*next, 1));
    state.Accept(*next);
  }
  Expect(state.decider().choice_closed && closing == " Done.</think>",
         "the learned choice uses the requested words and the family tag");
  request.messages.back().content = "Give a free-form answer.";
  Expect(own(), "free prose has no choice to close");
  request.reasoning.decider = ReasoningDecider::kObserve;
  const auto observe = arm(request).reasoning_loop_guard;
  Expect(observe && !observe->texts && observe->repeats == 4,
         "loop observation alone needs no token text table");
  request.reasoning.decider = ReasoningDecider::kLoops;
  const auto loops = arm(request).reasoning_loop_guard;
  Expect(loops && loops->answer.decider == ReasoningDecider::kLoops &&
             loops->min_period == 16 && loops->max_period == 256 &&
             loops->repeats == 4,
         "only explicit loop intervention is armed");
  request.tools.emplace_back();
  Expect(own(), "tools bypass the decider");
  request.tools.clear();
  request.response_format = superroc::sampling::JsonConstraint::Object();
  Expect(!arm(request).reasoning_loop_guard, "a schema starts the reply");
  request.response_format.reset();
  request.reasoning.enabled = false;
  Expect(!arm(request).reasoning_loop_guard, "thinking off wins");
  request.reasoning.enabled = true;
  request.messages.back().content = "Repeat this:\n```\nabc\n```";
  Expect(own(), "leave code blocks alone");
  request.messages.emplace_back(ChatRole::kAssistant, "ok");
  request.messages.emplace_back(ChatRole::kUser, "Go on");
  Expect(own(), "continued turns are untouched");
}

// The operator's words stand behind the opener at the end of the prompt, count
// inside the budget and come back as the beginning of the thought.
void TestOpeningWords() {
  using superroc::server::WriteOpeningWords;
  using superroc::tokenization::ChatRole;
  const ThoughtRunner runner(superroc::server::QwenReasoningTags(),
                             ThoughtRunner::Format::kQwen);
  const auto opened = [&](const ThoughtRunner& family,
                          const ChatRequest& request, std::string_view prompt,
                          Initial initial = Initial::kReasoning) {
    auto tokens = family.Tokenize(prompt);
    const auto text = WriteOpeningWords(family, request, initial, &tokens);
    Expect(family.Decode(tokens) == std::string(prompt) + text,
           "what the reader gets is what the prompt got, and nothing in front "
           "of it changed");
    return text;
  };
  const std::string prompt = "hi<think>old</think>yes<think>\n";
  ChatRequest request({{ChatRole::kUser, "Say hello."}});
  Expect(opened(runner, request, prompt).empty(), "no words by default");
  request.reasoning.open_message = "In short:";
  Expect(opened(runner, request, prompt) == "In short:",
         "the words begin the thought");
  Expect(opened(runner, request, "hi<think>\nI say").empty(),
         "a thought that a client began goes on as it is");
  Expect(opened(runner, request, "hi<think>\n\n</think>").empty(),
         "one that is closed already is not opened");
  request.reasoning.open_message = "Short.</think>I will";
  Expect(opened(runner, request, prompt) == "Short.",
         "the words cannot end the thought");
  request.reasoning.open_message = "In short:";
  request.reasoning.enabled = false;
  Expect(opened(runner, request, prompt).empty(), "nor with thinking off");
  request.reasoning.enabled = true;
  request.reasoning.budget_tokens = 0;
  Expect(opened(runner, request, prompt).empty(), "nor with a budget of none");
  request.reasoning.budget_tokens = 11;
  Expect(opened(runner, request, prompt).empty(),
         "words that use up the budget are left out");
  // The line behind the opener, nine letters of the words, two of the thought
  // and the line in front of the end.
  request.reasoning.budget_tokens = 13;
  const auto text = opened(runner, request, prompt);
  ThoughtReply reply(runner, request, prompt + text, Initial::kReasoning);
  Expect(text == "In short:" && reply.Write("a") == "a" &&
             reply.Write("b") == "ab\n</think>",
         "the words count inside the budget");

  request.reasoning.budget_tokens.reset();
  const ThoughtRunner flint(superroc::server::FlintReasoningTags());
  Expect(opened(flint, request, "hi", Initial::kAuto).empty(),
         "a model that opens its thought itself is left alone");
  request.messages.back().images.emplace_back();
  Expect(opened(runner, request, prompt).empty(),
         "nor does a prompt with pictures change");
}

// A reply whose beginning is settled gets it from the prompt, and its reader
// sees it all the same.
void TestSettledOpening() {
  using superroc::server::WriteSettledOpening;
  using superroc::tokenization::ChatRole;
  struct Settled : ThoughtRunner {
    using ThoughtRunner::ThoughtRunner;
    [[nodiscard]] std::string SettledOpening(
        const ChatRequest& request) const override {
      return request.reasoning.enabled.value_or(true) ? "" : "<think></think>";
    }
  };
  const Settled runner(superroc::server::QwenReasoningTags());
  ChatRequest request({{ChatRole::kUser, "Say hello."}});
  auto tokens = runner.Tokenize("hi");
  Expect(WriteSettledOpening(runner, request, &tokens).empty() &&
             runner.Decode(tokens) == "hi",
         "nothing is settled by default");
  request.reasoning.enabled = false;
  Expect(WriteSettledOpening(runner, request, &tokens) == "<think></think>" &&
             runner.Decode(tokens) == "hi<think></think>",
         "the prompt ends with the opening, and the reader gets it");
  request.messages.back().images.emplace_back();
  Expect(WriteSettledOpening(runner, request, &tokens).empty() &&
             runner.Decode(tokens) == "hi<think></think>",
         "a prompt with pictures stays as it is");
}

// Budgets of 0, 1 and 2 tokens for a model that would think forever: what the
// reply holds up to the answer, one token a letter. Everything in front of the
// tag is thought, and it is as long as the budget says.
void TestSmallBudgetsOfEveryFamily() {
  using namespace superroc::server;
  struct Family {
    std::string name;
    TextModelRunner::ReasoningTags tags;
    std::string prompt;
    /// What the model writes to open its thought; empty where the prompt does.
    std::string opener;
    /// Empty where the header of the thought is refused before it is written.
    std::array<std::string, 3> ends;
  };
  const std::array<std::string, 3> tag = {"</think>", "a</think>",
                                          "aa</think>"};
  const std::array<std::string, 3> line = {"</think>", "\n</think>",
                                           "a\n</think>"};
  const std::array<std::string, 3> lines = {"</think>\n\n", "\n</think>\n\n",
                                            "a\n</think>\n\n"};
  const auto none = [](auto&) {};
  std::vector<Family> families = {
      {"LFM2.5 8B", ChassisTags(none, "lfm2.5-8b-a1b"), "", "<think>", line},
      {"Flint", ChassisTags([](auto& c) { c.flint = true; }), "", "<think>",
       tag},
      {"NemoChonk",
       NemoChonkReasoningTags(),
       "",
       "[THINK]",
       {"[/THINK]", "a[/THINK]", "aa[/THINK]"}},
      {"Gemma 4",
       Gemma4ReasoningTags(),
       "",
       "<|channel>thought\n",
       {"<channel|>", "a<channel|>", "aa<channel|>"}},
      {"Gemma 4 behind a tool",
       Gemma4ReasoningTags(),
       "<|channel>thought\n",
       "",
       {"<channel|>", "a<channel|>", "aa<channel|>"}},
      {"Inkling 2",
       ChassisTags([](auto& c) { c.inkling2 = true; }),
       "<|message_model|>",
       "<|content_thinking|>",
       {"<|end_message|><|message_model|>", "a<|end_message|><|message_model|>",
        "aa<|end_message|><|message_model|>"}},
      {"Glimmer",
       ChassisTags([](auto& c) { c.attention_only = true; }),
       "<|start|>assistant",
       " to=self<|message|>",
       {"", "a<|eom|><|start|>assistant to=user<|message|>",
        "aa<|eom|><|start|>assistant to=user<|message|>"}}};
  // Where the prompt opens the thought: directly behind the tag, and behind
  // the line break that some templates write.
  for (const std::string blank : {"", "\n"}) {
    families.push_back(
        {"Qwen", ChassisTags(none), "<think>" + blank, "", line});
    families.push_back(
        {"Flash-Next", QwenReasoningTags(), "<think>" + blank, "", line});
    families.push_back(
        {"DeepSeek", DeepSeekReasoningTags(), "<think>" + blank, "", tag});
    families.push_back({"Ling 3", NativeCallReasoningTags("<tool_call>"),
                        "<think>" + blank, "", tag});
    families.push_back({"Nanbeige", ChassisTags(none, {}, true),
                        "<think>" + blank, "", lines});
    families.push_back({"MiniCPM5",
                        ChassisTags([](auto& c) { c.minicpm5 = true; }),
                        "<think>" + blank, "", lines});
    families.push_back({"LFM2.5 24B", ChassisTags(none, "lfm2.5-24b-a2b"),
                        "<think>" + blank, "", line});
    families.push_back(
        {"North",
         ChassisTags([](auto& c) { c.cohere2moe = true; }),
         "<|START_THINKING|>" + blank,
         "",
         {"<|END_THINKING|>", "a<|END_THINKING|>", "aa<|END_THINKING|>"}});
  }
  for (const auto& family : families)
    for (std::size_t budget = 0; budget < family.ends.size(); ++budget) {
      const ThoughtRunner runner(family.tags, ThoughtRunner::Format::kQwen);
      ChatRequest request({{superroc::tokenization::ChatRole::kUser, "Go."}});
      request.reasoning.enabled = true;
      request.reasoning.budget_tokens = budget;
      ThoughtReply thinks(
          runner, request, "Go." + family.prompt,
          family.opener.empty() ? Initial::kReasoning : Initial::kAuto);
      if (family.ends[budget].empty()) {
        (void)thinks.Write(" to=sel");
        Expect(thinks.sampler().IsBanned('f'),
               family.name + ": a budget of nothing opens no thought");
        continue;
      }
      std::string reply = thinks.Write(family.opener);
      for (int more = 0; more < 5 && reply.find(family.tags.ends.front()) ==
                                         std::string::npos;
           ++more)
        reply = thinks.Write("a");
      Expect(reply == family.opener + family.ends[budget],
             family.name + " with a budget of " + std::to_string(budget) +
                 ": " + reply);
    }
}

// The words may come from a client, and people paste the text that a model's
// card gives for this, tag and all.
void TestCloseMessageHoldsNoTags() {
  const ThoughtRunner runner(superroc::server::QwenReasoningTags(),
                             ThoughtRunner::Format::kQwen);
  const auto closes = [&](std::string words, std::size_t budget) {
    ChatRequest request({{superroc::tokenization::ChatRole::kUser, "Go."}});
    request.reasoning.budget_tokens = budget;
    request.reasoning.close_message = std::move(words);
    ThoughtReply thinks(runner, request, "Go.<think>\n", Initial::kReasoning);
    std::string reply = thinks.Write("");
    while (reply.size() < 40 && reply.find("</think>") == std::string::npos)
      reply = thinks.Write("a");
    Expect(!thinks.sampler().ForcedToken(), "nothing is left to force");
    return reply;
  };
  Expect(closes("\n\nTime is up.\n</think>\n\n", 16) ==
             "aa\n\nTime is up.\n</think>",
         "a pasted end is the family's own, written once");
  Expect(closes("Done.</think>Yes", 8) == "a Done.\n</think>",
         "nothing behind it reaches the answer");
  Expect(closes("</think>", 4) == "aaa\n</think>" &&
             closes("\n", 4) == "aaa\n</think>",
         "a tag or a line break alone are no words");
  Expect(closes("No <tool_call>", 8) == "aaaa No\n</think>",
         "a call does not begin in a thought");
  // A control token of no meaning to the thought is spelled in letters.
  ChatRequest request({{superroc::tokenization::ChatRole::kUser, "Go."}});
  request.reasoning.budget_tokens = 40;
  request.reasoning.close_message = "Stop <|end_message|>";
  superroc::sampling::SamplingConfig sampling;
  superroc::server::ArmReasoningControls(runner, request, Initial::kReasoning,
                                         runner.Tokenize("<think>\n"),
                                         &sampling);
  Expect(
      sampling.reasoning_budget &&
          std::ranges::count_if(sampling.reasoning_budget->forced,
                                [](auto token) { return token >= 256; }) == 1,
      "only the end of the thought is a control token");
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

// A runner whose passes of fewer than 128 rows take other kernels
// (prompt_min_pass_rows): beside other requests a prompt is read in steps, and
// none of them may be such a short pass that the same prompt does not have
// when it is read alone.
void TestStepsLeaveNoShortPass() {
  using Pass = std::pair<std::size_t, std::size_t>;
  const auto passes = [](std::size_t minimum, std::size_t tokens,
                         std::size_t stable, std::size_t warm,
                         std::size_t budget) {
    auto runner = std::make_shared<ComponentInPassRunner>();
    runner->prompt_min_pass_rows = minimum;
    TextRunnerPool pool(runner, 1);
    if (warm != 0) {
      auto first = pool.Acquire(std::vector<TextRunnerToken>(warm, 1), {}, {},
                                {}, true, warm);
      while (!first.prefill_complete())
        (void)first.Prefill(16384);
      first.Commit();
    }
    auto request = pool.Acquire(std::vector<TextRunnerToken>(tokens, 1), {}, {},
                                {}, true, stable);
    std::vector<Pass> out;
    std::size_t at = request.cached_prompt_tokens();
    while (!request.prefill_complete()) {
      const std::size_t rows = request.Prefill(budget).consumed_tokens;
      Expect(rows != 0, "a step reads something");
      out.emplace_back(at, at + rows);
      at += rows;
    }
    Expect(at == tokens, "the steps read the whole prompt");
    request.Invalidate();
    return out;
  };
  bool short_without = false;
  for (const std::size_t warm : {0, 1003}) {
    for (const std::size_t tokens :
         {1100, 1536, 1537, 1600, 2070, 2600, 3100, 3199, 3200, 4097}) {
      for (const std::size_t tail : {0, 7, 40, 200}) {
        const auto alone = passes(128, tokens, tokens - tail, warm, 16384);
        for (const std::size_t budget : {64, 128, 512}) {
          for (const auto& pass :
               passes(128, tokens, tokens - tail, warm, budget)) {
            const std::size_t rows = pass.second - pass.first;
            Expect(rows >= 128 || std::ranges::find(alone, pass) != alone.end(),
                   "a step leaves no short pass that the lone prompt lacks");
            Expect(rows < budget + 4 * 128, "a step stays near its budget");
          }
        }
        for (const auto& pass : passes(0, tokens, tokens - tail, warm, 512))
          short_without |= pass.second - pass.first < 128 &&
                           std::ranges::find(alone, pass) == alone.end();
      }
    }
  }
  Expect(short_without, "without the rule some prompt has such a pass");
}

// The same rule once more: the widest pass can hold the stable boundary and not
// the prompt end. The few tokens behind the boundary must not become a pass of
// their own, neither alone nor in steps.
void TestStableBoundaryLeavesNoShortRest() {
  const auto passes = [](std::size_t minimum, std::size_t tokens,
                         std::size_t tail, std::size_t budget) {
    auto runner = std::make_shared<ComponentInPassRunner>();
    runner->prompt_min_pass_rows = minimum;
    runner->pass_rows = 1024;
    runner->reach_prompt_end = true;
    TextRunnerPool pool(runner, 1);
    auto request = pool.Acquire(std::vector<TextRunnerToken>(tokens, 1), {}, {},
                                {}, true, tokens - tail);
    std::vector<std::size_t> out;
    while (!request.prefill_complete())
      out.push_back(request.Prefill(budget).consumed_tokens);
    request.Invalidate();
    return out;
  };
  bool short_without = false;
  for (std::size_t tokens = 1000; tokens < 1200; ++tokens) {
    for (const std::size_t tail : {2, 3, 4}) {
      for (const std::size_t budget : {512, 1024, 16384}) {
        std::size_t read = 0;
        for (const std::size_t rows : passes(128, tokens, tail, budget)) {
          Expect(rows >= 128 && rows <= 1024,
                 "no short pass behind the stable boundary");
          read += rows;
        }
        Expect(read == tokens, "the passes read the whole prompt");
      }
      const auto without = passes(0, tokens, tail, 16384);
      short_without |= without.back() < 128;
    }
  }
  Expect(short_without, "without the rule some prompt has such a pass");
}

// With the disk cache the rule holds where the runner copies inside a pass for
// the disk too. Where it cannot, the pass still ends at the boundary.
void TestStableBoundaryLeavesNoShortRestWithADisk() {
  for (const bool to_disk : {true, false}) {
    TemporaryDirectory directory;
    auto stats = std::make_shared<FakeStats>();
    auto runner = std::make_shared<InPassRunnerOver<PersistentSnapshotRunner>>(
        stats, "artifact-A");
    runner->to_disk = to_disk;
    runner->widest = 16;
    runner->min_rows = 4;
    TextRunnerPool pool(runner, 1,
                        TextRunnerDiskCacheOptions{
                            .directory = directory.path(),
                            .capacity_bytes = 4096,
                            .staging_capacity_bytes = 4096,
                        });
    auto request =
        pool.Acquire(std::vector<TextRunnerToken>(18, 1), {}, {}, {}, true, 16);
    while (!request.prefill_complete())
      (void)request.Prefill(64);
    request.Commit();
    Expect(stats->prefill_spans == (to_disk ? std::vector<std::size_t>{14, 4}
                                            : std::vector<std::size_t>{16, 2}),
           "the tokens behind the boundary are a short pass only for a runner "
           "that cannot copy inside a pass for the disk");
  }
}

// The other side of the same rule: read alone, a prompt a little longer than
// the widest pass must not end in a short pass that it does not have beside
// other requests.
void TestWidestPassLeavesNoShortRest() {
  const auto passes = [](std::size_t tokens, std::size_t budget,
                         std::size_t widest, std::size_t minimum) {
    std::vector<std::size_t> out;
    for (std::size_t left = tokens; left != 0; left -= out.back()) {
      out.push_back(PromptPassRows(left, budget, widest, minimum));
      Expect(out.back() != 0 && out.back() <= std::min(left, widest),
             "a pass holds something and fits");
    }
    return out;
  };
  constexpr std::size_t kAlone = std::numeric_limits<std::size_t>::max();
  for (const std::size_t minimum : {2, 128}) {
    for (const std::size_t widest : {512, 4096}) {
      for (std::size_t tokens = minimum; tokens < 3 * widest; ++tokens)
        for (const std::size_t rows : passes(tokens, kAlone, widest, minimum))
          Expect(rows >= minimum, "no short pass behind a wide one");
    }
  }
  Expect(passes(4100, kAlone, 4096, 128) == std::vector<std::size_t>{3972, 128},
         "the wide pass ends earlier");
  Expect(passes(4100, kAlone, 4096, 0) == std::vector<std::size_t>{4096, 4},
         "without a limit the pass is as wide as it can be");
  Expect(
      passes(8192, kAlone, 4096, 128) == std::vector<std::size_t>{4096, 4096},
      "full passes stay full");
  Expect(passes(100, kAlone, 4096, 128) == std::vector<std::size_t>{100},
         "a short prompt is one short pass");
  Expect(PromptPassRows(5000, 512, 4096, 128) == 512 &&
             PromptPassRows(5000, 0, 4096, 128) == 0,
         "a step budget is kept");
  Expect(PromptPassRows(5120, kAlone, 4096, 128, 5120) == 5120 &&
             PromptPassRows(5121, kAlone, 4096, 128, 5120) == 4096 &&
             PromptPassRows(4097, kAlone, 4096, 128, 5120) == 4097 &&
             PromptPassRows(4200, 4096, 4096, 128, 5120) == 4072,
         "the pass that ends a prompt may be longer, not past the budget");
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

// A session's bytes grow with the context: 1 GiB fixed plus 48 KiB a token.
void TestLargestFittingContext() {
  using superroc::server::LargestFittingContext;
  constexpr std::size_t kGiB = 1ULL << 30;
  const auto claim = [](std::uint32_t context) {
    return kGiB + static_cast<std::size_t>(context) * 48 * 1024;
  };
  Expect(LargestFittingContext(128000, 1, 16 * kGiB, claim) == 128000,
         "the whole context is served when it fits");
  Expect(LargestFittingContext(128000, 1, claim(128000), claim) == 128000,
         "the wanted context may fill the memory");
  for (const std::size_t sessions : {1U, 2U, 4U}) {
    const std::size_t capacity = 6 * kGiB;
    const auto context =
        LargestFittingContext(128000, sessions, capacity, claim);
    const auto step = std::max(1024U, std::bit_floor(context) / 8);
    Expect(context >= 2048 && context < 128000 && context % step == 0,
           "a smaller context is a round number");
    const std::size_t room = capacity - capacity / 16;
    Expect(sessions * claim(context) <= room &&
               sessions * claim(context + step) > room,
           "it is the largest round one that leaves a sixteenth free");
  }
  Expect(LargestFittingContext(128000, 1, 6 * kGiB, claim) ==
             LargestFittingContext(128000, 1, 6 * kGiB + (100U << 20), claim),
         "a little more free memory does not move the context");
  Expect(LargestFittingContext(128000, 1, kGiB, claim) == 0,
         "nothing fits below the fixed part");
  Expect(LargestFittingContext(128000, 1, 0, claim) == 0,
         "no memory serves no context");
  Expect(LargestFittingContext(1500, 1, kGiB, claim) == 0,
         "a short model context has no smaller step");
}

// The automatic fit with a made-up byte function: the native context is
// served when it fits, a smaller round one when half fits, 0 when nothing
// fits, less with more sessions, and an explicit context is untouched.
void TestFitAutomaticContext() {
  using superroc::server::FitAutomaticContext;
  constexpr std::size_t kGiB = 1ULL << 30;
  const auto claim = [](std::uint32_t context) {
    return kGiB + static_cast<std::size_t>(context) * 48 * 1024;
  };
  constexpr std::uint32_t kNative = 128000;
  Expect(FitAutomaticContext(kNative, 1, 16 * kGiB, 0, false, 0, claim,
                             /*automatic=*/true) == kNative,
         "the native context is served when it fits");
  const std::uint32_t half =
      FitAutomaticContext(kNative, 1, claim(kNative) / 2, 0, false, 0, claim,
                          /*automatic=*/true);
  const std::uint32_t step = std::max(1024U, std::bit_floor(half) / 8);
  Expect(half < kNative && half % step == 0,
         "half the memory serves the round value below");
  Expect(FitAutomaticContext(kNative, 1, kGiB, 0, false, 0, claim,
                             /*automatic=*/true) == 0,
         "nothing fits below the fixed part");
  const std::uint32_t one = FitAutomaticContext(kNative, 1, 6 * kGiB, 0, false,
                                                0, claim, /*automatic=*/true);
  const std::uint32_t four = FitAutomaticContext(kNative, 4, 6 * kGiB, 0, false,
                                                 0, claim, /*automatic=*/true);
  Expect(one > 0 && four > 0 && four <= one,
         "four sessions serve no more than one");
  Expect(FitAutomaticContext(kNative, 4, 0, 0, true, 8 * kGiB, claim,
                             /*automatic=*/false) == kNative,
         "an explicit context stays untouched");
  using superroc::server::AutomaticContextFreeBytes;
  Expect(AutomaticContextFreeBytes(40 * kGiB, 0, false, kGiB) == 39 * kGiB,
         "a card of its own keeps nothing back for others");
  Expect(AutomaticContextFreeBytes(40 * kGiB, 0, true, kGiB) == 35 * kGiB,
         "shared memory keeps room for the other programs");
  Expect(AutomaticContextFreeBytes(40 * kGiB, 8 * kGiB, true, 0) == 8 * kGiB,
         "that room does not shorten the user's limit");
  Expect(AutomaticContextFreeBytes(10 * kGiB, 8 * kGiB, true, 0) == 6 * kGiB,
         "less free memory than the limit decides");
  Expect(AutomaticContextFreeBytes(3 * kGiB, 0, true, 0) == 0 &&
             AutomaticContextFreeBytes(9 * kGiB, 0, true, 6 * kGiB) == 0,
         "too little memory gives nothing, not a wrapped number");
  // A second session nobody asked for: only with the whole context for both
  // and memory to spare.
  using superroc::server::AutomaticSessions;
  constexpr std::size_t kSpare = superroc::server::kSecondSessionSpareBytes;
  const std::size_t both = 2 * claim(kNative);
  Expect(AutomaticSessions(kNative, both + kSpare, 0, false, 0, claim) == 2,
         "two sessions where both fit with memory to spare");
  Expect(
      AutomaticSessions(kNative, both + kSpare - 2, 0, false, 0, claim) == 1 &&
          AutomaticSessions(kNative, both, 0, false, 0, claim) == 1 &&
          AutomaticSessions(kNative, both + kSpare, both / 2, false, 0,
                            claim) == 1,
      "else one");
}

void TestPromptCopyBudget() {
  using superroc::server::PromptCopyBudgetBytes;
  constexpr std::size_t kGiB = 1ULL << 30;
  Expect(PromptCopyBudgetBytes(90 * kGiB, 0, 4 * kGiB, false) == 90 * kGiB,
         "without a limit the free memory is the budget");
  Expect(PromptCopyBudgetBytes(6 * kGiB, 0, 4 * kGiB, true) == 3 * kGiB,
         "a dedicated card keeps half free");
  // 16 GiB card, 5 GiB of weights, a limit of 8 GiB and 7 GiB of sessions:
  // 4 GiB are free, which is less than the limit, but only 1 GiB is left of it.
  Expect(PromptCopyBudgetBytes(4 * kGiB, 8 * kGiB, 7 * kGiB, false) == kGiB,
         "the limit holds when less than the limit is free");
  Expect(PromptCopyBudgetBytes(4 * kGiB, 8 * kGiB, 7 * kGiB, true) == kGiB / 2,
         "and on a dedicated card too");
  Expect(PromptCopyBudgetBytes(4 * kGiB, 8 * kGiB, 9 * kGiB, false) == 1,
         "sessions above the limit leave nothing for copies");
  Expect(PromptCopyBudgetBytes(2 * kGiB, 64 * kGiB, kGiB, false) == 2 * kGiB,
         "free memory still bounds the budget");
}

// The pass is the widest that serves the whole context. When none does, a
// narrower one has to bring a quarter more context.
void TestFitSession() {
  using superroc::server::FitSession;
  constexpr std::array<std::uint32_t, 4> kPasses{4096, 2048, 1024, 512};
  const auto fit = [&](std::array<std::uint32_t, 4> contexts) {
    std::size_t asked = 0;
    return FitSession(128000, kPasses, [&](std::uint32_t pass) {
      Expect(pass == kPasses.at(asked), "passes are tried widest first");
      return contexts.at(asked++);
    });
  };
  const auto is = [](superroc::server::SessionFit got, std::uint32_t context,
                     std::uint32_t pass) {
    return got.context == context && got.prompt_batch == pass;
  };
  Expect(is(fit({128000, 0, 0, 0}), 128000, 4096),
         "the widest pass stays when the context fits");
  Expect(is(fit({114688, 128000, 0, 0}), 128000, 2048),
         "a narrower pass serves the whole context");
  Expect(is(fit({3072, 28672, 40960, 45056}), 40960, 1024),
         "a tenth more context is not worth another halving");
  Expect(is(fit({98304, 106496, 110592, 114688}), 98304, 4096),
         "a little more context is not worth slower prompts");
  Expect(is(fit({0, 0, 0, 8192}), 8192, 512),
         "the narrowest pass may be the only one that fits");
  Expect(fit({0, 0, 0, 0}).context == 0, "nothing fits");

  // A context the user asked for.
  const auto asked = [&](std::array<std::uint32_t, 4> contexts,
                         std::uint32_t tight) {
    return FitSession(
        8192, kPasses,
        [&](std::uint32_t pass) {
          return contexts.at(static_cast<std::size_t>(
              std::ranges::find(kPasses, pass) - kPasses.begin()));
        },
        [tight](std::uint32_t pass) {
          Expect(pass == 512, "only the narrowest pass goes without spare");
          return tight;
        });
  };
  Expect(is(asked({7168, 8192, 8192, 8192}, 8192), 8192, 2048),
         "a narrower pass with memory to spare comes first");
  Expect(is(asked({0, 4096, 6144, 7168}, 8192), 8192, 512),
         "no context that fits is refused");
  Expect(is(asked({0, 4096, 6144, 7168}, 7680), 6144, 1024),
         "a context that does not fit names one that does");
}

namespace {

/// A runner whose prompt copies are allocations of their own, so the
/// host-memory floor governs them.
template<typename Base>
class DeviceCopies : public Base {
public:
  using Base::Base;
  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    auto descriptor = Base::Descriptor();
    descriptor.capabilities.snapshot_device_copies = true;
    return descriptor;
  }
};

void TestSnapshotRoomMath() {
  using superroc::server::MeminfoTotalBytes;
  using superroc::server::ResolveSnapshotFloorBytes;
  const auto SnapshotRoomBytesFromMeminfo =
      [](std::string_view meminfo, superroc::server::SnapshotFloor floor,
         std::size_t retained = 0) -> std::optional<std::int64_t> {
    const auto available = superroc::server::MeminfoAvailableBytes(meminfo);
    if (!available)
      return std::nullopt;
    return superroc::server::SnapshotRoom(*available, floor, retained);
  };
  constexpr std::int64_t kib = 1024;
  Expect(MeminfoTotalBytes("MemTotal:       8000000 kB\n") == 8000000 * kib,
         "MemTotal parses to bytes");
  Expect(!MeminfoTotalBytes("MemAvailable:  8000000 kB\n"),
         "missing MemTotal keeps the caller's fallback");
  Expect(
      SnapshotRoomBytesFromMeminfo("MemAvailable:  100 kB\n", {}) == 100 * kib,
      "room without a floor is MemAvailable");
  Expect(
      SnapshotRoomBytesFromMeminfo("MemAvailable:  100 kB\nCmaFree:  10 kB\n",
                                   {.bytes = 50 * 1024}) == 40 * kib,
      "room subtracts CMA pages and the floor");
  Expect(SnapshotRoomBytesFromMeminfo("MemAvailable:  100 kB\n",
                                      {.bytes = 200 * 1024}) == -100 * kib,
         "room goes negative under the floor");
  Expect(!SnapshotRoomBytesFromMeminfo("MemTotal:  8000000 kB\n", {}),
         "missing MemAvailable keeps main's behaviour");
  // A machine with less free memory than the floor keeps the minimum, until
  // only 4 GiB are free.
  constexpr superroc::server::SnapshotFloor floor{
      .bytes = std::size_t{20} << 30, .minimum = std::size_t{500} << 20};
  constexpr std::int64_t mib = 1 << 20;
  const auto room = [&](int available_gib, std::size_t retained_mib) {
    return SnapshotRoomBytesFromMeminfo(
               "MemAvailable:  " + std::to_string(available_gib << 20) +
                   " kB\n",
               floor, retained_mib << 20)
               .value() /
           mib;
  };
  Expect(room(6, 0) == 500 && room(6, 120) == 380 && room(6, 500) == 0,
         "6 GiB free under a floor of 20 GiB: the minimum, less what is held");
  Expect(room(6, 2000) == -1500, "above the minimum the floor takes back");
  Expect(room(4, 0) == 0 && room(3, 120) == -1024,
         "4 GiB stay free whatever the minimum");
  Expect(room(30, 2000) == 10240, "above the floor the minimum does not count");
  // A copy for the disk alone is written and freed: on the heap it needs only
  // the last 4 GiB free, in GPU memory it obeys the floor like any other.
  using superroc::server::DiskCopyFloor;
  auto heap = floor;
  heap.heap_copies = true;
  const auto disk_room = [&](superroc::server::SnapshotFloor copy) {
    return superroc::server::SnapshotRoom(std::uint64_t{22} << 30,
                                          DiskCopyFloor(copy), 0) /
           mib;
  };
  Expect(disk_room(heap) == 18 * 1024 && disk_room(floor) == 2 * 1024,
         "only a heap copy for the disk may go below the floor");
  heap.bytes = std::size_t{1} << 30;
  Expect(DiskCopyFloor(heap).bytes == heap.bytes,
         "a smaller floor stays as it is");
  Expect(!ResolveSnapshotFloorBytes(0), "floor 0 is off");
  Expect(ResolveSnapshotFloorBytes(123) == 123, "explicit floors pass through");
}

void TestSnapshotFloorFlagOptions() {
  {
    auto stats = std::make_shared<FakeStats>();
    auto runner = std::make_shared<DeviceCopies<SnapshotRunner>>(stats);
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
    auto runner = std::make_shared<DeviceCopies<SnapshotRunner>>(stats);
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
  const auto total = superroc::server::MeminfoTotalBytes(text.str());
  if (!total.has_value() || *total == 0)
    return;  // Needs readable MemTotal.
  class OversizedSnapshotRunner final
      : public DeviceCopies<PersistentSnapshotRunner> {
  public:
    using DeviceCopies<PersistentSnapshotRunner>::DeviceCopies;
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
  // No change of the free memory can satisfy a floor of all memory.
  const auto floor = static_cast<std::size_t>(*total);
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

// Heap copies are freed when they are written, so a conversation without room
// above the floor is still saved on disk, at the prompt end and at a prefix
// that another prompt shares.
void TestFloorLetsHeapCopiesReachTheDisk() {
  const auto available = superroc::server::SnapshotAvailableBytes(true);
  if (!available.has_value() || available->Usable() < (std::uint64_t{5} << 30))
    return;  // Needs a machine that says what is free, and 4 GiB on top.
  class HeapSnapshotRunner final
      : public DeviceCopies<PersistentSnapshotRunner> {
  public:
    using DeviceCopies<PersistentSnapshotRunner>::DeviceCopies;
    bool heap{true};
    [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
      auto claim = DeviceCopies<PersistentSnapshotRunner>::ResourceClaim();
      claim.retained_snapshot_heap_copies = heap;
      return claim;
    }
  };
  std::ifstream meminfo("/proc/meminfo");
  std::ostringstream text;
  text << meminfo.rdbuf();
  // No change of the free memory can satisfy a floor of all memory.
  const auto floor = static_cast<std::size_t>(
      superroc::server::MeminfoTotalBytes(text.str()).value());
  for (const bool heap : {true, false}) {
    TemporaryDirectory directory;
    auto stats = std::make_shared<FakeStats>();
    auto runner =
        std::make_shared<HeapSnapshotRunner>(stats, "artifact-heap-floor");
    runner->heap = heap;
    // Each prompt has a server of its own: the first copy is on the disk then.
    const auto serve = [&](std::vector<TextRunnerToken> prompt) {
      TextRunnerPool pool(runner, 1,
                          TextRunnerDiskCacheOptions{
                              .directory = directory.path(),
                              .capacity_bytes = 4096,
                              .staging_capacity_bytes = 4096,
                              .shared_prefix_min_tokens = 2,
                              .min_checkpoint_step_tokens = 0,
                          },
                          {.capacity_bytes = 0, .floor_bytes = floor});
      auto request = pool.Acquire(std::move(prompt));
      while (!request.prefill_complete())
        (void)request.Prefill(64);
      request.CapturePromptSnapshot();
      return request.Commit();
    };
    const auto first = serve({1, 2, 3, 4});
    Expect(first.snapshot_bytes == 0 && (first.disk_queued_bytes > 0) == heap,
           "a copy without room above the floor goes to the disk if it is on "
           "the heap");
    const auto second = serve({1, 2, 3, 5, 6});
    Expect(second.shared_prefix_snapshots == (heap ? 1U : 0U),
           "so does a prefix that two prompts share");
  }
}

void TestFloorOffMatchesMainNumbers() {
  // With the floor off the capacity callable takes main's
  // numbers (cgroup included), not the 32 GiB static cap. Claims above any
  // test host's headroom, so the host binds deterministically: every Strix
  // A Strix Halo machine has 128 GiB total, hence a ceiling below 128 GiB.
  if (superroc::server::HostSnapshotCeilingBytes() >= (std::size_t{128} << 30))
    return;
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<DeviceCopies<SnapshotRunner>>(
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
  auto runner = std::make_shared<DeviceCopies<SnapshotRunner>>(stats);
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

void TestLoadNamesTheConversationThatDoesNotFit() {
  class ConversationRunner final : public SnapshotRunner {
  public:
    using SnapshotRunner::SnapshotRunner;
    [[nodiscard]] std::optional<std::size_t> SavedConversationBytes(
        std::size_t tokens, const TextRunnerState*) const override {
      return bytes_a_token ? std::optional(tokens * bytes_a_token)
                           : std::nullopt;
    }
    std::size_t bytes_a_token{0};
  };
  // The runner's context is 64 tokens, its budget 256 bytes.
  const auto load = [](std::size_t bytes_a_token, std::size_t capacity,
                       std::size_t ceiling) {
    auto runner = std::make_shared<ConversationRunner>(
        std::make_shared<FakeStats>(), 64, 256,
        /*retained_snapshot_capacity_bytes=*/256);
    runner->bytes_a_token = bytes_a_token;
    runner->retained_snapshot_ceiling_bytes = ceiling;
    std::ostringstream log;
    auto* previous = std::clog.rdbuf(log.rdbuf());
    {
      TextRunnerPool pool(runner, 1, std::nullopt,
                          {.capacity_bytes = capacity, .floor_bytes = 0});
    }
    std::clog.rdbuf(previous);
    const auto text = log.str();
    const auto start = text.find("event=snapshot_cache_small ");
    if (start == std::string::npos)
      return std::string{};
    return std::string(text.find("[WARN]") != std::string::npos ? "WARN "
                                                                : "INFO ") +
           text.substr(start, text.find(" available_bytes=", start) - start);
  };
  Expect(load(0, 0, 256).empty(), "a runner that cannot tell logs nothing");
  Expect(load(2, 0, 256).empty(), "two whole conversations fit");
  Expect(load(3, 0, 256) ==
             "INFO event=snapshot_cache_small reason=long_context "
             "context_tokens=64 "
             "conversation_bytes=192 usable_bytes=256 conversations=1",
         "one whole conversation fits, not two");
  Expect(load(5, 0, 1024) ==
             "WARN event=snapshot_cache_small reason=long_context "
             "context_tokens=64 "
             "conversation_bytes=320 usable_bytes=256 conversations=0",
         "a whole conversation does not fit");
  Expect(load(5, 1024, 1024).empty(), "an explicit budget makes the room");
}

void TestLittleFreeMemoryKeepsShortConversations() {
  using superroc::server::MeasureSnapshotCache;
  using superroc::server::SnapshotFloor;
  constexpr std::uint64_t gib = 1ULL << 30;
  constexpr std::size_t eight = 500'000'000;
  constexpr SnapshotFloor automatic{.bytes = 20 * gib, .minimum = eight};
  // A conversation of 8K tokens takes about 130 MB.
  const auto busy =
      MeasureSnapshotCache(130'000'000, 32 * gib, automatic, 6 * gib);
  Expect(
      busy.usable_bytes == eight && busy.conversations == 3 && busy.below_floor,
      "6 GiB free under a floor of 20 GiB keep short conversations");
  const auto roomy =
      MeasureSnapshotCache(130'000'000, 32 * gib, automatic, 60 * gib);
  Expect(roomy.usable_bytes == 32 * gib && !roomy.below_floor,
         "the budget binds where the floor leaves more");
  const auto full =
      MeasureSnapshotCache(130'000'000, 32 * gib, automatic, 4 * gib);
  Expect(full.usable_bytes == 0 && full.conversations == 0,
         "nothing is kept once only 4 GiB are free");
  const auto capped =
      MeasureSnapshotCache(130'000'000, 200'000'000, automatic, 6 * gib);
  Expect(capped.usable_bytes == 200'000'000,
         "a smaller --cache-ram-bytes binds the minimum too");
  const auto chosen = MeasureSnapshotCache(
      130'000'000, 32 * gib, SnapshotFloor{.bytes = 20 * gib}, 6 * gib);
  Expect(chosen.usable_bytes == 0 && !chosen.below_floor,
         "a floor without a minimum empties the cache");

  using superroc::server::kSnapshotMinimumBytes;
  using superroc::server::SnapshotMinimumBytes;
  static_assert(SnapshotMinimumBytes(0) == kSnapshotMinimumBytes);
  static_assert(SnapshotMinimumBytes(740'000'000) == 740'000'000,
                "one conversation of 8K tokens, when it is larger");
  static_assert(SnapshotMinimumBytes(740'000'000, 200'000'000) == 200'000'000,
                "a runner may want less");
  static_assert(SnapshotMinimumBytes(0, 4 * gib) == 4 * gib, "or more");
  // A runner that asks for 7.6 GB gets what 4 GiB of free memory leave.
  constexpr SnapshotFloor large{
      .bytes = 20 * gib, .minimum = SnapshotMinimumBytes(0, 7'600'000'000)};
  const auto short_of_memory =
      MeasureSnapshotCache(130'000'000, 32 * gib, large, 10 * gib);
  Expect(short_of_memory.usable_bytes == 6 * gib && short_of_memory.below_floor,
         "10 GiB free: 6 GiB of the 7.6 GB");
  const auto enough =
      MeasureSnapshotCache(130'000'000, 32 * gib, large, 40 * gib);
  Expect(enough.usable_bytes == 20 * gib && !enough.below_floor,
         "40 GiB free: all that the floor leaves");
}

// Every kind of runner keeps something below the automatic floor by itself.
void TestEveryRunnerKeepsAMinimum() {
  if (!superroc::server::DefaultSnapshotFloorBytes().has_value())
    return;
  const auto check = [](const std::string& kind, const auto& runner,
                        std::size_t floor_option, std::size_t expected) {
    std::ostringstream log;
    auto* previous = std::clog.rdbuf(log.rdbuf());
    {
      TextRunnerPool pool(runner, 1, std::nullopt,
                          {.capacity_bytes = 0, .floor_bytes = floor_option});
    }
    std::clog.rdbuf(previous);
    Expect(
        log.str().find(" minimum_bytes=" + std::to_string(expected) + " ") !=
            std::string::npos,
        kind + " keeps " + std::to_string(expected) + " bytes: " + log.str());
  };
  constexpr auto automatic =
      superroc::server::TextRunnerRamCacheOptions::kAutomaticFloorBytes;
  using superroc::server::kSnapshotMinimumBytes;
  const auto stats = std::make_shared<FakeStats>();
  check("a runner that cannot tell its sizes",
        std::make_shared<DeviceCopies<SnapshotRunner>>(stats), automatic,
        kSnapshotMinimumBytes);
  check(
      "a runner with a disk tier",
      std::make_shared<DeviceCopies<PersistentSnapshotRunner>>(stats, "kinds"),
      automatic, kSnapshotMinimumBytes);

  class Sized final : public DeviceCopies<PersistentSnapshotRunner> {
  public:
    Sized(std::shared_ptr<FakeStats> stats, std::size_t bytes_a_token,
          std::size_t wanted)
        : DeviceCopies<PersistentSnapshotRunner>(std::move(stats), "sized", 256,
                                                 262144),
          bytes_a_token_(bytes_a_token),
          wanted_(wanted) {}
    std::optional<std::size_t> SavedConversationBytes(
        std::size_t tokens, const TextRunnerState*) const override {
      return tokens * bytes_a_token_;
    }
    TextRunnerResourceClaim ResourceClaim() const override {
      auto claim = DeviceCopies<PersistentSnapshotRunner>::ResourceClaim();
      superroc::server::ClaimHostSnapshots(claim, wanted_);
      return claim;
    }

  private:
    std::size_t bytes_a_token_, wanted_;
  };
  check("small conversations", std::make_shared<Sized>(stats, 10240, 0),
        automatic, kSnapshotMinimumBytes);
  check("large conversations", std::make_shared<Sized>(stats, 100'000, 0),
        automatic, 819'200'000);
  check("a runner that wants less",
        std::make_shared<Sized>(stats, 100'000, 64'000'000), automatic,
        64'000'000);
  check("a runner that wants more",
        std::make_shared<Sized>(stats, 100'000, 7'600'000'000), automatic,
        7'600'000'000);
  check("a floor that the operator chose",
        std::make_shared<Sized>(stats, 100'000, 0), std::size_t{1} << 30, 0);
  check("no floor", std::make_shared<Sized>(stats, 100'000, 0), 0, 0);
}

/// A model whose copies are host buffers, with the geometry of its file.
struct HostCopyFamily {
  std::string name;
  std::function<std::size_t(std::uint32_t)> bytes;
  /// Tokens of the short conversations that eight copies are counted in.
  std::uint32_t short_tokens;
  /// Eight of them: the fixed cache of the versions before.
  std::size_t fixed_cache;
  /// A saved conversation of 20,000 tokens.
  std::size_t long_conversation;
};

/// The rows a saved Gemma conversation shares with a longer one: exactly the
/// full blocks' planes, which end where the engine's snapshot ends.
void TestGemma4FullBlockRows() {
  superroc::models::gemma4::Config c;
  c.block_count = 12;
  c.sliding_window = 1024;
  c.key_length = c.value_length = 512;
  c.key_length_swa = c.value_length_swa = 256;
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    c.head_count_kv.push_back(b == 5 ? 2 : 8);
    c.sliding_window_pattern.push_back(b % 6 == 5 ? 0 : 1);
  }
  for (const std::uint32_t tokens : {1U, 1023U, 1024U, 5000U, 40000U}) {
    const auto rows = superroc::server::Gemma4FullBlockRows(c, tokens, 64);
    Expect(rows.size() == 2 && rows[0].bytes == 2ULL * 2 * 512 * tokens &&
               rows[1].bytes == 2ULL * 8 * 512 * tokens,
           "one plane per full block, one row per token");
    Expect(rows[0].offset + rows[0].bytes == rows[1].offset &&
               rows[1].offset + rows[1].bytes ==
                   64 + superroc::server::Gemma4SnapshotBytes(c, tokens),
           "the planes stand last in the snapshot, in block order");
  }
}

std::vector<HostCopyFamily> HostCopyFamilies() {
  // Every sixth block attends to the whole context, the others to a window.
  const auto gemma = [](std::uint32_t blocks, std::uint32_t kv_heads) {
    superroc::models::gemma4::Config c;
    c.block_count = blocks;
    c.vocab_size = 262144;
    c.sliding_window = 1024;
    c.key_length = c.value_length = 512;
    c.key_length_swa = c.value_length_swa = 256;
    for (std::uint32_t b = 0; b < blocks; ++b) {
      const bool full = b % 6 == 5;
      c.head_count_kv.push_back(full ? kv_heads / 4 : kv_heads);
      c.sliding_window_pattern.push_back(full ? 0 : 1);
    }
    return [c](std::uint32_t tokens) {
      return superroc::server::Gemma4SavedConversationBytes(c, tokens);
    };
  };
  superroc::models::raon1::Config raon;
  raon.block_count = 25;
  raon.vocab_size = 259840;
  raon.num_heads = 40;
  raon.kda_head_dim = 128;
  raon.ssm_conv_kernel = 4;
  raon.kv_lora_rank = 512;
  raon.rotary_dim = 64;
  for (std::uint32_t b = 0; b < 25; ++b)
    raon.head_count_kv.push_back(b % 4 == 3 || b == 24 ? 1 : 0);
  const auto ling = [](std::uint32_t tokens) {
    namespace ling3 = superroc::models::ling3;
    // 42 layers of 32 heads x 128, seven of them with latent rows.
    constexpr ling3::SnapshotShape shape{
        .layers = 42,
        .mla_layers = 7,
        .fixed_floats = 3 * 3 * 4096 + 32 * 128 * 128,
        .row_floats = 512 + 64};
    return ling3::SessionSnapshotBytesAt(
        ling3::StateSnapshotBytesAt(shape, tokens), 157184, tokens);
  };
  return {
      {"gemma4 26B", gemma(30, 8), 2600, 1912211760, 415564070},
      {"gemma4 31B", gemma(60, 16), 2600, 7623676320, 1659109940},
      {"raon1",
       [raon](std::uint32_t tokens) {
         return superroc::models::raon1::SnapshotBytesAt(raon, tokens);
       },
       2600, 747890432, 374183104},
      {"ling3", ling, 3200, 1172198336, 417542392},
  };
}

/// Claims its cache like the runners of these families.
class HostCopyRunner final : public DeviceCopies<SnapshotRunner> {
public:
  explicit HostCopyRunner(HostCopyFamily family)
      : DeviceCopies<SnapshotRunner>(std::make_shared<FakeStats>()),
        family_(std::move(family)) {}
  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    auto descriptor = DeviceCopies<SnapshotRunner>::Descriptor();
    descriptor.max_context = 262144;
    return descriptor;
  }
  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    TextRunnerResourceClaim claim;
    superroc::server::ClaimHostSnapshots(
        claim, 8 * family_.bytes(family_.short_tokens));
    // Not the memory of the machine that runs this test.
    claim.retained_snapshot_ceiling_bytes = std::size_t{100} << 30;
    return claim;
  }
  [[nodiscard]] std::optional<std::size_t> SavedConversationBytes(
      std::size_t tokens, const TextRunnerState*) const override {
    return family_.bytes(static_cast<std::uint32_t>(tokens));
  }

private:
  HostCopyFamily family_;
};

void TestHostCopyFamiliesKeepLongConversations() {
  using superroc::server::MeasureSnapshotCache;
  using superroc::server::SnapshotFloor;
  constexpr std::size_t gib = std::size_t{1} << 30;
  constexpr auto automatic =
      superroc::server::TextRunnerRamCacheOptions::kAutomaticMaxBytes;
  for (const auto& family : HostCopyFamilies()) {
    const auto name = family.name + ": ";
    Expect(family.bytes(20000) == family.long_conversation,
           name + "20,000 tokens take " + std::to_string(family.bytes(20000)));
    const auto whole = family.bytes(262144);
    Expect(whole > family.fixed_cache,
           name + "the fixed cache did not hold one whole context");
    Expect(MeasureSnapshotCache(whole, automatic,
                                SnapshotFloor{.bytes = 20 * gib}, 60 * gib)
                   .conversations >= 2,
           name + "two whole contexts fit where memory allows");

    const auto load = [&](std::size_t capacity, std::size_t floor) {
      std::ostringstream log;
      auto* previous = std::clog.rdbuf(log.rdbuf());
      {
        TextRunnerPool pool(std::make_shared<HostCopyRunner>(family), 1,
                            std::nullopt,
                            {.capacity_bytes = capacity, .floor_bytes = floor});
      }
      std::clog.rdbuf(previous);
      return log.str();
    };
    // --cache-ram-bytes goes above the automatic budget and below the fixed
    // cache.
    for (const std::size_t chosen :
         {std::size_t{0}, 48 * gib, family.fixed_cache / 2})
      Expect(load(chosen, gib)
                     .find(" capacity_bytes=" +
                           std::to_string(chosen == 0 ? automatic : chosen) +
                           " ") != std::string::npos,
             name + "--cache-ram-bytes " + std::to_string(chosen));
    if (!superroc::server::DefaultSnapshotFloorBytes().has_value())
      continue;
    Expect(load(0, gib).find(" floor_bytes=" + std::to_string(gib) +
                             " minimum_bytes=0 ") != std::string::npos,
           name + "--cache-floor-bytes is kept to the byte");
    // Little free memory: what the fixed cache held stays, within what is free.
    // That cache took up to half of the memory that was free at load.
    Expect(
        load(0,
             superroc::server::TextRunnerRamCacheOptions::kAutomaticFloorBytes)
                .find(" minimum_bytes=" + std::to_string(family.fixed_cache) +
                      " ") != std::string::npos,
        name + "the minimum is what the fixed cache held");
    // The automatic floors of machines with 128 GiB and 64 GiB.
    for (const std::size_t floor : {20 * gib, 64 * gib / 6})
      for (const std::size_t available :
           {4 * gib, 5 * gib, 8 * gib, 10 * gib, 16 * gib, 24 * gib}) {
        const auto usable =
            MeasureSnapshotCache(
                whole, automatic,
                SnapshotFloor{.bytes = floor, .minimum = family.fixed_cache},
                available)
                .usable_bytes;
        const auto text = name + std::to_string(usable) + " bytes with " +
                          std::to_string(available) + " free";
        Expect(usable <= available - 4 * gib, text + " leave 4 GiB");
        if (available < 8 * gib)
          Expect(usable == std::min(family.fixed_cache, available - 4 * gib),
                 text);
        else
          Expect(usable >= std::min(family.fixed_cache, available / 2),
                 text + " are no less than before");
      }
  }
}

// A container may use 24 GiB of a machine with 128 GiB: copies on the heap
// count against that limit, copies in GPU memory do not.
void TestHeapCopiesStayBelowAContainerLimit() {
  namespace fs = std::filesystem;
  using superroc::server::SnapshotFloor;
  using superroc::server::SnapshotRoomBytes;
  using superroc::server::SystemSnapshotCeilingBytes;
  constexpr std::int64_t gib = std::int64_t{1} << 30;
  constexpr std::int64_t kib = 1024;
  const auto root = fs::temp_directory_path() /
                    ("superroc_container_test_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root / "group/server");
  const auto write = [&](const char* name, const std::string& text) {
    std::ofstream(root / name) << text << "\n";
  };
  const superroc::server::HostMemoryFiles files{
      .meminfo = root / "meminfo",
      .cgroup_root = root / "group",
      .cgroup_membership = root / "membership"};
  write("meminfo", "MemTotal: " + std::to_string(128 * gib / kib) +
                       " kB\nMemAvailable: " + std::to_string(100 * gib / kib) +
                       " kB");
  write("membership", "0::/server");
  write("group/server/memory.max", std::to_string(24 * gib));
  write("group/server/memory.current", std::to_string(14 * gib));

  const auto whole_machine = static_cast<std::size_t>(96 * gib);
  Expect(SystemSnapshotCeilingBytes(false, files) == whole_machine,
         "GPU copies may use what the machine has free, less 4 GiB");
  TextRunnerResourceClaim claim;
  superroc::server::ClaimHostSnapshots(claim, 0, files);
  Expect(claim.retained_snapshot_ceiling_bytes == 6 * gib,
         "--cache-ram-bytes stays below what the container has left");
  Expect(claim.retained_snapshot_heap_copies, "and so does every copy");

  // The automatic floor: a sixth of the machine there, and for heap copies a
  // sixth of the container's limit in the container.
  constexpr auto kAutomatic =
      superroc::server::TextRunnerRamCacheOptions::kAutomaticFloorBytes;
  const auto automatic = [&](bool heap_copies) {
    return superroc::server::ResolveSnapshotFloor(kAutomatic, heap_copies,
                                                  files)
        .value();
  };
  Expect(automatic(false).bytes == static_cast<std::size_t>(20 * gib) &&
             !automatic(false).container_bytes,
         "GPU copies: of the machine, 20 GiB at most");
  Expect(automatic(true).bytes == static_cast<std::size_t>(20 * gib) &&
             automatic(true).container_bytes == 4 * gib,
         "heap copies: of the container as well");
  Expect(SnapshotRoomBytes(automatic(true), 0, files) == 6 * gib,
         "a container with 10 GiB free has room for more than the minimum");
  Expect(!superroc::server::ResolveSnapshotFloor(5 * gib, true, files)
              ->container_bytes,
         "a floor that the operator chose holds in both");
  write("group/memory.max", std::to_string(12 * gib));
  Expect(automatic(true).container_bytes == 2 * gib,
         "a smaller limit of a parent group counts");
  write("group/memory.max", "max");
  // Little is free on the machine itself: its own floor counts, not the small
  // one of the container.
  write("meminfo", "MemTotal: " + std::to_string(128 * gib / kib) +
                       " kB\nMemAvailable: " + std::to_string(10 * gib / kib) +
                       " kB");
  write("group/server/memory.max", std::to_string(16 * gib));
  write("group/server/memory.current", std::to_string(3 * gib));
  auto busy = automatic(true);
  Expect(SnapshotRoomBytes(busy, 0, files) == -10 * gib,
         "a container takes nothing from below the floor of the machine");
  busy.minimum = 1 * gib;
  Expect(SnapshotRoomBytes(busy, 0, files) == 1 * gib,
         "but keeps the minimum there");
  Expect(SnapshotRoomBytes(superroc::server::DiskCopyFloor(busy), 0, files) ==
             6 * gib,
         "a copy for the disk leaves 4 GiB on the machine");
  write("group/server/memory.current", std::to_string(9 * gib));
  Expect(SnapshotRoomBytes(superroc::server::DiskCopyFloor(busy), 0, files) ==
             7 * gib - 16 * gib / 6,
         "and the smaller floor in the container");
  write("meminfo", "MemTotal: " + std::to_string(128 * gib / kib) +
                       " kB\nMemAvailable: " + std::to_string(100 * gib / kib) +
                       " kB");
  write("group/server/memory.max", std::to_string(24 * gib));
  write("group/server/memory.current", std::to_string(14 * gib));

  constexpr std::size_t minimum = 2 * gib;
  const SnapshotFloor heap{.bytes = static_cast<std::size_t>(5 * gib),
                           .minimum = minimum,
                           .heap_copies = true};
  auto device = heap;
  device.heap_copies = false;
  Expect(SnapshotRoomBytes(device, 0, files) == 95 * gib,
         "room for GPU copies comes from the machine");
  Expect(SnapshotRoomBytes(heap, 0, files) == 5 * gib,
         "room for heap copies comes from the container");
  const auto use = superroc::server::MeasureSnapshotCache(
      0, superroc::server::TextRunnerRamCacheOptions::kAutomaticMaxBytes, heap,
      superroc::server::SnapshotAvailableBytes(true, files));
  Expect(use.usable_bytes == 5 * gib,
         "the automatic budget holds no more than the container allows");

  // The server grows: the minimum stays, then the last 4 GiB come first.
  write("group/server/memory.current", std::to_string(18 * gib));
  Expect(SnapshotRoomBytes(heap, 0, files) == 2 * gib, "the minimum stays");
  write("group/server/memory.current", std::to_string(19 * gib));
  Expect(SnapshotRoomBytes(heap, 0, files) == 1 * gib,
         "the minimum leaves 4 GiB of the container free");
  write("group/server/memory.current", std::to_string(22 * gib));
  Expect(SnapshotRoomBytes(heap, 0, files) == -2 * gib,
         "a full container takes copies back");

  // Without a limit, and with a machine that has less left than the limit.
  write("group/server/memory.max", "max");
  Expect(SnapshotRoomBytes(heap, 0, files) == 95 * gib,
         "no limit: the machine decides");
  write("group/server/memory.max", std::to_string(24 * gib));
  write("group/server/memory.current", std::to_string(2 * gib));
  write("meminfo", "MemAvailable: " + std::to_string(12 * gib / kib) + " kB");
  Expect(SnapshotRoomBytes(heap, 0, files) == 7 * gib,
         "the smaller of the two counts");
  fs::remove_all(root);
}

void TestSnapshotCopiesOnADedicatedCardIgnoreHostMemory() {
  // The copies are in the card's memory, so the claim is the only limit:
  // neither the host's headroom nor a floor may shrink or refuse them.
  class LocalVramRunner final : public SnapshotRunner {
  public:
    using SnapshotRunner::SnapshotRunner;
    [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
      auto descriptor = SnapshotRunner::Descriptor();
      descriptor.capabilities.snapshot_device_copies = true;
      descriptor.capabilities.snapshot_local_vram = true;
      return descriptor;
    }
  };
  constexpr std::size_t kClaim = std::size_t{1} << 50;  // above any host
  const auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<LocalVramRunner>(
      stats, 64, 256, /*retained_snapshot_capacity_bytes=*/kClaim);
  runner->retained_snapshot_ceiling_bytes = kClaim;
  std::ostringstream log;
  auto* previous = std::clog.rdbuf(log.rdbuf());
  {
    TextRunnerPool pool(
        runner, 1, std::nullopt,
        {.capacity_bytes = kClaim / 2, .floor_bytes = std::size_t{1} << 60});
    auto request = pool.Acquire({1, 2, 3});
    Expect(static_cast<bool>(request), "request acquires beside a full host");
    (void)request.Prefill(3);
    request.CapturePromptSnapshot();
    Expect(stats->snapshot_captures == 1,
           "the copy is made whatever the host has free");
  }
  std::clog.rdbuf(previous);
  const auto output = log.str();
  const auto event = output.find("event=snapshot_cache_configured ");
  Expect(event != std::string::npos, "startup reports snapshot limits");
  const auto line = output.substr(event, output.find('\n', event) - event);
  Expect(line.find("capacity_bytes=" + std::to_string(kClaim / 2) + " ") !=
             std::string::npos,
         "host memory does not cap copies in GPU memory");
  Expect(output.find("reason=copies_in_gpu_memory") != std::string::npos,
         "an explicit floor names why it does not apply");
  Expect(output.find("host_floor") == std::string::npos,
         "no copy is dropped for host memory");

  // Without --cache-ram-bytes the runner's own claim is the limit.
  const auto automatic_stats = std::make_shared<FakeStats>();
  auto automatic = std::make_shared<LocalVramRunner>(
      automatic_stats, 64, 256, /*retained_snapshot_capacity_bytes=*/kClaim);
  TextRunnerPool pool(
      automatic, 1, std::nullopt,
      {.capacity_bytes = 0, .floor_bytes = std::size_t{1} << 60});
  auto request = pool.Acquire({1, 2, 3});
  (void)request.Prefill(3);
  request.CapturePromptSnapshot();
  Expect(automatic_stats->snapshot_captures == 1,
         "the automatic limit makes the copy too");
}

void TestAutomaticDiskCacheGivesWayWithoutBacking() {
  auto runner = std::make_shared<ComponentInPassRunner>();
  runner->component_ceiling = 4ULL << 20;
  runner->no_backing = true;
  // --cache-disk is automatic by default: it gives way with the RAM cache. A
  // directory the user named does not.
  for (const bool automatic : {true, false}) {
    TemporaryDirectory directory;
    bool started = false;
    try {
      TextRunnerPool with_disk(runner, 1,
                               TextRunnerDiskCacheOptions{
                                   .directory = directory.path(),
                                   .capacity_bytes = std::size_t{8} << 20,
                                   .staging_capacity_bytes = 1 << 20,
                                   .min_checkpoint_step_tokens = 0,
                                   .automatic = automatic,
                               });
      started = true;
    } catch (const superroc::server::ComponentBackingTooSmall&) {
    }
    Expect(started == automatic,
           "only an automatic disk cache gives way without backing");
  }
}

void TestNoDiskOnlyCopyOnADedicatedCard() {
  // A copy that found no room in the cache may still be made for the disk. On
  // a dedicated card it would take the memory the cache leaves free.
  class OversizedRunner : public PersistentSnapshotRunner {
  public:
    using PersistentSnapshotRunner::PersistentSnapshotRunner;
    [[nodiscard]] std::size_t SnapshotPayloadBytes(
        const TextRunnerState&) const override {
      return std::size_t{1} << 20;
    }
  };
  class OversizedVramRunner final : public OversizedRunner {
  public:
    using OversizedRunner::OversizedRunner;
    [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
      auto descriptor = OversizedRunner::Descriptor();
      descriptor.capabilities.snapshot_device_copies = true;
      descriptor.capabilities.snapshot_local_vram = true;
      return descriptor;
    }
  };
  const auto captures = [](auto make) {
    TemporaryDirectory directory;
    const auto stats = std::make_shared<FakeStats>();
    auto runner = make(stats);
    TextRunnerPool pool(runner, 1,
                        TextRunnerDiskCacheOptions{
                            .directory = directory.path(),
                            .capacity_bytes = std::size_t{8} << 20,
                            .staging_capacity_bytes = std::size_t{4} << 20,
                            .min_checkpoint_step_tokens = 0,
                        },
                        {.capacity_bytes = 0, .floor_bytes = 0});
    auto request = pool.Acquire({1, 2, 3});
    (void)request.Prefill(3);
    request.CapturePromptSnapshot();
    (void)request.Commit();
    return stats->snapshot_captures;
  };
  static constexpr std::size_t kRoom = std::size_t{1} << 10;
  Expect(captures([](auto stats) {
           return std::make_shared<OversizedRunner>(stats, "disk-only", kRoom);
         }) == 1,
         "shared memory: a copy without room in the cache still goes to disk");
  Expect(captures([](auto stats) {
           return std::make_shared<OversizedVramRunner>(stats, "disk-only",
                                                        kRoom);
         }) == 0,
         "dedicated card: no copy outside the cache's share");
}

void TestSharedPrefixIsSavedOnADedicatedCard() {
  // A shared prefix is first seen by the disk cache. A dedicated card makes no
  // copy for the disk alone, so with room in the cache the prefix is kept
  // there and written from it.
  class VramRunner final : public PersistentSnapshotRunner {
  public:
    using PersistentSnapshotRunner::PersistentSnapshotRunner;
    [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
      auto descriptor = PersistentSnapshotRunner::Descriptor();
      descriptor.capabilities.snapshot_device_copies = true;
      descriptor.capabilities.snapshot_local_vram = true;
      return descriptor;
    }
  };
  TemporaryDirectory directory;
  const TextRunnerDiskCacheOptions disk_cache{
      .directory = directory.path(),
      .capacity_bytes = 8192,
      .staging_capacity_bytes = 4096,
      .shared_prefix_min_tokens = 2,
      .shared_prefix_max_boundaries = 4,
  };
  auto runner = std::make_shared<VramRunner>(
      std::make_shared<FakeStats>(), "artifact-A", std::size_t{1} << 20);
  {
    TextRunnerPool pool(runner, 1, disk_cache);
    auto request = pool.Acquire({7, 7, 7, 1, 2});
    (void)request.Prefill(8);
    (void)request.Commit();
  }
  {
    TextRunnerPool pool(runner, 1, disk_cache);
    auto request = pool.Acquire({7, 7, 7, 3, 4, 5});
    Expect(request.Prefill(8).consumed_tokens == 3,
           "dedicated card: prefill stops at the shared prefix");
    (void)request.Prefill(8);
    Expect(request.Commit().shared_prefix_snapshots == 1,
           "dedicated card: the shared prefix is saved where prefill stopped");
  }
  TextRunnerPool pool(runner, 1, disk_cache);
  auto request = pool.Acquire({7, 7, 7, 9});
  Expect(request.cache_disk_hit() && request.cached_prompt_tokens() == 3,
         "dedicated card: the next conversation restores the shared prefix");
  request.Invalidate();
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

// The copy inside the last pass of a prompt. Beside other requests a prompt is
// read in steps that end anywhere, and a plain session has no token to continue
// from behind such a step. It keeps the copy there too; if it did not, the
// prompt would end in another pass than when it is read alone.
void TestPlainSessionKeepsCopyInsideLastPass() {
  using superroc::server::CanCheckpointInsidePass;
  for (const std::size_t position : {0, 1, 512, 1024, 4096}) {
    for (const bool ready : {false, true}) {
      Expect(CanCheckpointInsidePass(position, /*with_drafter=*/false, ready),
             "a plain session keeps the copy behind any step");
      Expect(CanCheckpointInsidePass(position, /*with_drafter=*/true, ready) ==
                 (position == 0 || ready),
             "a drafter needs what the passes before it left");
    }
  }
}

// A made-up Glimmer vocabulary: the four control tokens of a reply and the
// pieces of a header.
struct GlimmerWords {
  static constexpr TextRunnerToken kStart = 10;
  static constexpr TextRunnerToken kMessage = 11;
  static constexpr TextRunnerToken kEom = 12;
  static constexpr TextRunnerToken kEot = 13;
  static constexpr TextRunnerToken kAssistant = 20;
  static constexpr TextRunnerToken kTo = 21;
  static constexpr TextRunnerToken kWideTo = 22;
  static constexpr TextRunnerToken kEquals = 23;
  static constexpr TextRunnerToken kSelf = 24;
  static constexpr TextRunnerToken kUser = 30;
  static constexpr TextRunnerToken kTool = 31;
  static constexpr TextRunnerToken kWord = 40;

  [[nodiscard]] std::string_view Text(TextRunnerToken token) const {
    switch (token) {
      case kStart:
        return "<|start|>";
      case kMessage:
        return "<|message|>";
      case kEom:
        return "<|eom|>";
      case kEot:
        return "<|eot|>";
      case kAssistant:
        return "assistant";
      case kTo:
        return " to";
      case kWideTo:
        return "  to";
      case kEquals:
        return "=";
      case kSelf:
        return "self";
      case kUser:
        return "user";
      case kTool:
        return "functions.x";
      case kWord:
        return "thought";
      default:
        return "";
    }
  }
};

// A turn that ends right behind the first thought goes on: the reply writes
// its answer or its call after the thought.
void TestGlimmerThoughtEndGoesOn() {
  const GlimmerWords words;
  const superroc::server::GlimmerThoughtEnd marks{
      .start = words.kStart,
      .message = words.kMessage,
      .eom = words.kEom,
      .eot = words.kEot,
  };
  const auto decode = [&words](TextRunnerToken token) {
    return words.Text(token);
  };
  const auto go_on = [&marks, &decode](
                         TextRunnerToken token,
                         std::span<const TextRunnerToken> sequence) {
    return superroc::server::GoOnAfterThought(marks, token, sequence, decode);
  };
  const std::vector<TextRunnerToken> first_thought{
      words.kStart, words.kAssistant, words.kTo,  words.kEquals,
      words.kSelf,  words.kMessage,   words.kWord};
  Expect(go_on(words.kEot, first_thought) == words.kEom,
         "a turn that ends behind its first thought goes on");
  const std::vector<TextRunnerToken> second_thought{
      words.kStart, words.kAssistant, words.kTo,   words.kEquals,
      words.kSelf,  words.kMessage,   words.kWord, words.kEom,
      words.kStart, words.kAssistant, words.kTo,   words.kEquals,
      words.kSelf,  words.kMessage,   words.kWord};
  Expect(go_on(words.kEot, second_thought) == words.kEot,
         "a second thought keeps the end of the turn");
  const std::vector<TextRunnerToken> answer{
      words.kStart, words.kAssistant, words.kTo,  words.kEquals,
      words.kUser,  words.kMessage,   words.kWord};
  Expect(go_on(words.kEot, answer) == words.kEot,
         "an answer to the user keeps the end of the turn");
  const std::vector<TextRunnerToken> no_recipient{
      words.kStart, words.kAssistant, words.kMessage, words.kWord};
  Expect(go_on(words.kEot, no_recipient) == words.kEot,
         "a message without a recipient keeps the end of the turn");
  const std::vector<TextRunnerToken> call{
      words.kStart, words.kAssistant, words.kTo,  words.kEquals,
      words.kTool,  words.kMessage,   words.kWord};
  Expect(go_on(words.kEot, call) == words.kEot,
         "a call keeps the end of the turn");
  const std::vector<TextRunnerToken> spaced{
      words.kStart, words.kAssistant, words.kWideTo, words.kEquals,
      words.kSelf,  words.kMessage,   words.kWord};
  Expect(go_on(words.kEot, spaced) == words.kEom,
         "a header with other white space names the model itself");
  Expect(go_on(words.kWord, first_thought) == words.kWord,
         "a token that is not the end of a turn stays");
  const std::vector<TextRunnerToken> without_message{
      words.kStart, words.kAssistant, words.kTo};
  Expect(go_on(words.kEot, without_message) == words.kEot,
         "a reply without a message keeps the end of the turn");
  Expect(go_on(words.kEot, std::span<const TextRunnerToken>()) == words.kEot,
         "an empty sequence keeps the end of the turn");
  std::vector<TextRunnerToken> long_header{words.kStart};
  for (int index = 0; index < 17; ++index)
    long_header.push_back(words.kWord);
  long_header.push_back(words.kMessage);
  long_header.push_back(words.kWord);
  Expect(go_on(words.kEot, long_header) == words.kEot,
         "a header of seventeen tokens is no header");
  const std::vector<TextRunnerToken> earlier_turn{
      words.kStart, words.kAssistant, words.kTo,   words.kEquals,
      words.kSelf,  words.kMessage,   words.kWord, words.kEot,
      words.kStart, words.kAssistant, words.kTo,   words.kEquals,
      words.kUser,  words.kMessage,   words.kWord};
  Expect(go_on(words.kEot, earlier_turn) == words.kEot,
         "the current reply decides, not an earlier turn");
  const std::vector<TextRunnerToken> earlier_turn_and_thought{
      words.kStart, words.kAssistant, words.kTo,   words.kEquals,
      words.kSelf,  words.kMessage,   words.kWord, words.kEot,
      words.kStart, words.kAssistant, words.kTo,   words.kEquals,
      words.kSelf,  words.kMessage,   words.kWord};
  Expect(go_on(words.kEot, earlier_turn_and_thought) == words.kEom,
         "the current reply decides: its first thought goes on");
}

}  // namespace

void TestContinuedMessageState() {
  using superroc::server::ChatRequest;
  using State = superroc::server::TextGenerationBackend::InitialOutputState;
  class Runner : public FakeRunner {
  public:
    using FakeRunner::FakeRunner;
    State InitialOutputState(const ChatRequest& /*request*/) const override {
      return State::kReasoning;
    }
    std::string SettledOpening(const ChatRequest& /*request*/) const override {
      return "x";
    }
  };
  class Continues final : public Runner {
  public:
    using Runner::Runner;
    std::string_view ContinueRefusedOn() const override { return {}; }
  };
  ChatRequest request({{superroc::tokenization::ChatRole::kUser, "hi"},
                       {superroc::tokenization::ChatRole::kAssistant, "Hel"}});
  request.reasoning.enabled = true;
  request.reasoning.open_message = "Let me see";
  const Runner refuses(std::make_shared<FakeStats>());
  const Continues runner(std::make_shared<FakeStats>());
  superroc::sampling::SamplingConfig sampling;
  static_cast<void>(
      superroc::server::ConstrainChatRequest(request, refuses, &sampling));
  assert(superroc::server::OutputStateFor(runner, request) ==
         State::kReasoning);
  request.continue_final_message = true;
  static_cast<void>(
      superroc::server::ConstrainChatRequest(request, runner, &sampling));
  // The thought is closed, and nothing is written behind the client's text.
  assert(superroc::server::OutputStateFor(runner, request) == State::kContent);
  std::vector<superroc::server::TextRunnerToken> prompt{1, 2, 3};
  assert(
      superroc::server::WriteSettledOpening(runner, request, &prompt).empty());
  assert(superroc::server::WriteOpeningWords(runner, request, State::kReasoning,
                                             &prompt)
             .empty());
  assert(prompt.size() == 3);
  std::string error;
  try {
    static_cast<void>(
        superroc::server::ConstrainChatRequest(request, refuses, &sampling));
  } catch (const std::invalid_argument& refusal) {
    error = refusal.what();
  }
  assert(error ==
         "'continue_final_message' is not supported on models of this family");
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--independent-cold") {
    if (::setenv("SUPERROC_COLD_NO_SNAPSHOTS", "1", 1) != 0 ||
        ::setenv("SUPERROC_TAIL_CAPTURE", "192", 1) != 0)
      return 2;
    if (::setenv("SUPERROC_COLD_SKIP_COPIES", "1", 1) != 0)
      return 2;
    TestIndependentColdText();
    TestComponentBudgetPressure();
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
  TestContinuedMessageState();
  TestGemma4FullBlockRows();
  TestLlamaRenderPrompt();
  TestLlamaIncrementalTextNotExact();
  TestRawPromptBosRule();
  TestPromptCountingValidatesCapabilitiesBeforeInference();
  TestPlainSessionKeepsCopyInsideLastPass();
  TestGlimmerThoughtEndGoesOn();
  TestFlintToolGrammarStartsInTheAutoPhase();
  TestChannelReplies();
  TestReplySpansFollowTheFamily();
  TestEveryFamilyEndsItsThought();
  TestPenaltyDoesNotSeeTheEnginesWords();
  TestThinkingControlsHoldWithToolsAndJson();
  TestThinkingControlsOfMessages();
  TestThinkingControlsOnLaterTurns();
  TestThinkingControlsOfAChannelHeader();
  TestThinkingBudgetFollowsTheGrammar();
  TestThoughtEndsAndCloseMessage();
  TestAnswerWatchOfAFamily();
  TestOffLeavesTheThoughtAlone();
  TestAlwaysThinksBeforeAFormat();
  TestQuotedThoughtEnd();
  TestThoughtShowsACall();
  TestForcedCallOpening();
  TestRequestDecider();
  TestOpeningWords();
  TestSettledOpening();
  TestSmallBudgetsOfEveryFamily();
  TestCloseMessageHoldsNoTags();
  TestServerInstructionsAreFraming();
  TestUnconstrainedNativeToolsSkipTheGrammar();
  TestPreparedConstraintVocabularyKeepsGrammarBehavior();
  // The cache warning assertion in this binary matches the plain "[WARN]
  // [cache]" text captured from a redirected sink; a TTY stderr tints it.
  ::setenv("NO_COLOR", "1", 1);
  TestLargestFittingContext();
  TestFitAutomaticContext();
  TestPromptCopyBudget();
  TestFitSession();
  TestInPassStableCheckpoint();
  TestInPassRefusalKeepsThePassShape();
  TestInPassFailureRetainsOnlyCompletedCheckpoints();
  TestPausedPromptBesideAFullCache();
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
  std::ostringstream light_log;
  auto* previous = std::clog.rdbuf(light_log.rdbuf());
  TestLightPromptSnapshot();
  std::clog.rdbuf(previous);
  const auto message = light_log.str();
  Expect(
      message.find("event=light_copy tokens=4 bytes=") != std::string::npos &&
          message.find("event=light_copy") ==
              message.rfind("event=light_copy") &&
          message.find(" instead_of=") != std::string::npos,
      "one light copy reports both sizes");

  std::ostringstream normal_log;
  previous = std::clog.rdbuf(normal_log.rdbuf());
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

  TestComponentBudgetPressure();
  TestSnapshotCacheCapacityIsReportedAtStartup();
  TestMeminfoAvailableExcludesFreeCma();
  TestCgroupAvailableCountsReclaimableCache();
  TestStepsLeaveNoShortPass();
  TestStableBoundaryLeavesNoShortRest();
  TestStableBoundaryLeavesNoShortRestWithADisk();
  TestWidestPassLeavesNoShortRest();
  TestSnapshotStartupReportsSelectedLimits();
  TestAutomaticDiskCacheIsSizedFromTheModel();
  TestPersistentSnapshotRestoresAcrossPools();
  TestLongerPrefixPrice();
  TestLongerDiskPrefixBeatsAnEarlyPointInMemory();
  TestInPassCheckpointReachesTheDisk();
  TestAFailedInPassCopyKeepsTheReply();
  TestSavedRowsKeepThePassWhole();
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
  TestSnapshotRoomMath();
  TestSnapshotFloorFlagOptions();
  TestFloorRefusesDiskCaptureWithoutRamReserve();
  TestFloorLetsHeapCopiesReachTheDisk();
  TestFloorOffMatchesMainNumbers();
  TestFloorBindingAtLoadWarns();
  TestLoadNamesTheConversationThatDoesNotFit();
  TestLittleFreeMemoryKeepsShortConversations();
  TestEveryRunnerKeepsAMinimum();
  TestHostCopyFamiliesKeepLongConversations();
  TestHeapCopiesStayBelowAContainerLimit();
  TestSnapshotCopiesOnADedicatedCardIgnoreHostMemory();
  TestNoDiskOnlyCopyOnADedicatedCard();
  TestSharedPrefixIsSavedOnADedicatedCard();
  TestAutomaticDiskCacheGivesWayWithoutBacking();
  TestSnapshotFloorNotApplicableToSharedRows();
  std::cout << "All text model runner tests passed\n";
  return 0;
}
