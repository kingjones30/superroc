#include "src/cli/serve/component_text_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <numeric>
#include <semaphore>
#include <thread>

#include "src/cli/serve/text_model_runner.hpp"
#include "tests/cache/fake_adapter.hpp"

using namespace superroc;
using namespace superroc::server;
using namespace superroc::cache::testing;
namespace {
struct State final : TextRunnerState {
  FakeAdapter& adapter;
  cache::Slot& slot;
  State(FakeAdapter& adapter, cache::Slot& slot)
      : adapter(adapter), slot(slot) {}
  void Invalidate() noexcept override { (void)adapter.Invalidate(slot); }
};
class Runner : public TextModelRunner {
public:
  ReasoningTags ReasoningBudgetTags() const override {
    return {"<think>", "</think>", {"</think>"}};
  }

  mutable FakeAdapter* adapter{};
  mutable std::size_t captures{};
  bool defer_idle{};
  // Called before a stream is handed to any thread but the first one.
  std::function<void()> background_stream;
  bool in_pass{};
  bool partial{};
  std::size_t row_blocks{2048}, private_blocks{128};
  mutable std::size_t through_calls{};
  bool UsesComponentCache() const override { return true; }
  TextRunnerDescriptor Descriptor() const override {
    return {.model_id = "component-fake",
            .state_abi = "component-fake-v1",
            .max_context = 4096,
            .capabilities = {.incremental_prefill = true,
                             .snapshot = true,
                             .fork = true,
                             .final_token_advance_required = false,
                             .prefix_reuse = true,
                             .in_pass_checkpoint = in_pass,
                             .partial_prefill_retention = partial}};
  }
  TextRunnerResourceClaim ResourceClaim() const override {
    return {.state_capacity_bytes = 1ULL << 30,
            .per_request_state_bytes = 256,
            .retained_snapshot_capacity_bytes = 1ULL << 22};
  }
  std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{TextExecutionPlanKind::kSerial, 1},
            {TextExecutionPlanKind::kBatched, 2}};
  }
  std::vector<TextRunnerToken> Tokenize(std::string_view) const override {
    return {1};
  }
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeText(
      std::string_view text) const override {
    return Tokenize(text);
  }
  std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest&) const override {
    return std::vector<TextRunnerToken>{1};
  }
  std::string Decode(std::span<const TextRunnerToken>) const override {
    return "";
  }
  std::unique_ptr<TextRunnerState> CreateState() const override {
    throw std::logic_error("legacy state must never be constructed");
  }
  // Image prompts carry their cache identity in the context.
  void SetPromptContext(
      TextRunnerState&,
      std::shared_ptr<const TextPromptContext>) const override {}
  std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger& ledger, std::size_t) const override {
    struct Block {
      cache::ResourceCharge pool;
      std::span<std::byte> data;
      std::shared_ptr<const void> owner;
    };
    auto blocks = std::make_shared<std::vector<Block>>();
    // Physical backing commits once, before any request; assigned owner tokens
    // account for the entire block including unused bytes.
    auto data = std::make_shared<std::vector<std::byte>>(row_blocks * 16 +
                                                         private_blocks * 64);
    for (std::size_t i = 0; i < row_blocks + private_blocks; ++i) {
      const auto size = i < row_blocks ? 16ULL : 64ULL;
      const auto offset =
          i < row_blocks ? i * 16 : row_blocks * 16 + (i - row_blocks) * 64;
      auto reservation =
          ledger.Reserve(cache::ResourceCategory::kBackingFree, size);
      auto bytes = std::span(*data).subspan(offset, size);
      blocks->push_back({reservation.Convert(), bytes,
                         std::shared_ptr<const void>(data, bytes.data())});
    }
    auto resources = std::make_unique<ComponentCacheResources>();
    resources->adapter = std::make_unique<FakeAdapter>();
    adapter = dynamic_cast<FakeAdapter*>(resources->adapter.get());
    resources->owner = blocks;
    resources->stream = [this, foreground = std::this_thread::get_id()]()
        -> std::unique_ptr<cache::Stream> {
      if (defer_idle && std::this_thread::get_id() != foreground)
        return {};
      if (background_stream && std::this_thread::get_id() != foreground)
        background_stream();
      return std::make_unique<FakeStream>(true);
    };
    resources->transfer_batch_size = 4;
    resources->payload_capacity = [data] { return data->size(); };
    resources->allocate = [this, blocks,
                           data](const cache::PayloadRequest& request) {
      for (const auto& block : *blocks) {
        if ((request.category == cache::ResourceCategory::kPrivateState) !=
            (block.data.size() == 64))
          continue;
        try {
          auto reservation = std::make_shared<cache::ResourceReservation>(
              block.pool.ReserveBacking(request.category));
          ++captures;
          return ComponentCaptureBuffer{
              block.data,
              [reservation, owner = block.owner] {
                return cache::Payload::Committed(reservation->Convert(), owner);
              },
              data.get(),
              [reservation, owner = block.owner, bytes = block.data, request](
                  cache::SlotLease& lease, auto source) {
                return cache::Payload::Borrowed(
                    lease.Borrow(request.component, request.first, request.end,
                                 std::move(*reservation), owner,
                                 bytes.first(request.bytes), source));
              }};
        } catch (const std::bad_alloc&) {
        }
      }
      throw cache::ResourceExhausted();
    };
    resources->staging = [](std::size_t size) {
      auto data = std::make_shared<std::vector<std::uint8_t>>(size);
      return cache::StagingAllocation{data, *data};
    };
    resources->copy_observed_rows = [](auto source, auto destination,
                                       cache::Stream& stream) {
      return dynamic_cast<FakeStream&>(stream).Submit([source, destination] {
        std::memcpy(destination.data(), source.data(), destination.size());
        return cache::TransferResult::kSucceeded;
      });
    };
    return resources;
  }
  std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    return std::make_unique<State>(dynamic_cast<FakeAdapter&>(adapter), slot);
  }
  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    const auto& s = dynamic_cast<State&>(state);
    assert(s.adapter.Positions(s.slot).front().valid_rows == position);
  }
  TextPrefillStep Prefill(TextRunnerState& state,
                          std::span<const TextRunnerToken> prompt,
                          std::size_t offset,
                          std::size_t budget) const override {
    auto& s = dynamic_cast<State&>(state);
    const auto count = std::min(budget, prompt.size() - offset);
    s.adapter.Append(s.slot, prompt.subspan(offset, count),
                     prompt.subspan(offset, count));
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
    ++through_calls;
    auto& s = dynamic_cast<State&>(state);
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
  TextDecodeSelection SelectNext(TextRunnerState& state,
                                 sampling::SamplerState&) const override {
    auto& s = dynamic_cast<State&>(state);
    return {.token = static_cast<TextRunnerToken>(
                s.adapter.RecurrentHash(s.slot) % 100000),
            .piece = "x"};
  }
  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& s = dynamic_cast<State&>(state);
    s.adapter.Append(s.slot, {&token, 1}, {&token, 1});
  }
  std::size_t CheckpointPosition(const TextRunnerState& state) const override {
    const auto& s = dynamic_cast<const State&>(state);
    return s.adapter.Positions(s.slot).front().valid_rows;
  }
};
void BudgetUsesAllocatedSlotsInsteadOfLazyStateClaim() {
  class BudgetRunner final : public Runner {
  public:
    mutable std::size_t committed{};
    TextRunnerResourceClaim ResourceClaim() const override {
      auto claim = Runner::ResourceClaim();
      claim.state_capacity_bytes = 4ULL << 30;
      // Capacity includes image storage allocated only when requested. It is
      // much larger than remaining memory, but these text slots fit.
      claim.per_request_state_bytes = 1ULL << 30;
      claim.temporary_scratch_bytes = 0;
      claim.retained_snapshot_capacity_bytes = adapter ? 1 << 20 : 2 << 20;
      claim.retained_snapshot_ceiling_bytes = adapter ? 2 << 20 : 4 << 20;
      return claim;
    }
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->commit_backing = [this, &ledger](std::size_t budget) {
        assert(ledger.Limits().ram_bytes == budget);
        committed = budget;
      };
      return resources;
    }
  };
  for (const auto requested : {0ULL, 3ULL << 20}) {
    auto runner = std::make_shared<BudgetRunner>();
    TextRunnerPool pool(runner, 2, {}, {.capacity_bytes = requested});
    assert(runner->committed == (requested ? 2ULL << 20 : 1ULL << 20));
    std::vector<TextRunnerToken> prompt{10, 11, 12, 13};
    auto request = pool.Acquire(prompt);
    while (!request.prefill_complete())
      (void)request.Prefill(8);
    assert(request.SelectNext().token != 0);
  }
}
void Prefill(TextRunnerPool::Request& request) {
  while (!request.prefill_complete())
    (void)request.Prefill(8);
}
TextRunnerToken Generate(TextRunnerPool::Request& request) {
  const auto token = request.SelectNext().token;
  request.Advance();
  return token;
}
void InPassCapturePreservesBoundaryAndLiveTail() {
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto cold_runner = std::make_shared<Runner>();
  TextRunnerPool cold_pool(cold_runner, 1);
  auto cold =
      cold_pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, false);
  Prefill(cold);
  const auto expected = Generate(cold);
  cold.Invalidate();
  for (const bool fail : {false, true}) {
    auto runner = std::make_shared<Runner>();
    runner->in_pass = true;
    TextRunnerPool pool(runner, 2);
    auto seed =
        pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, 35);
    if (fail)
      runner->adapter->FailNextTransfer();
    const auto step = seed.Prefill(64);
    assert(step.consumed_tokens == 40 && step.decode_ready);
    assert(runner->through_calls == 1);
    assert(Generate(seed) == expected);
    if (fail) {
      seed.Invalidate();
      continue;
    }
    (void)seed.Commit();
    auto branch = prompt;
    branch.back() = 999;
    auto restored =
        pool.Acquire(branch, sampling::SamplingConfig{}, {}, {}, true, 35);
    assert(restored.cached_prompt_tokens() == 35);
    Prefill(restored);
    const auto resumed = Generate(restored);
    restored.Invalidate();
    auto independent =
        cold_pool.Acquire(branch, sampling::SamplingConfig{}, {}, {}, false);
    Prefill(independent);
    assert(Generate(independent) == resumed);
    independent.Invalidate();
  }
}
// A copy on another thread reads state that only the thread running the model
// may complete, so the runner is asked to finish it there right before.
void BackgroundCopyIsPreparedByTheModelThread() {
  struct PreparedRunner final : Runner {
    const std::thread::id model_thread = std::this_thread::get_id();
    mutable std::atomic<int> prepared{0};
    mutable std::atomic<int> unprepared_copies{0};
    mutable std::atomic<int> background_copies{0};
    bool refuse{};
    void PrepareBackgroundCopy(TextRunnerState&) const override {
      assert(std::this_thread::get_id() == model_thread);
      if (refuse)
        throw std::runtime_error("nothing to copy");
      ++prepared;
    }
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->allocate = [this, allocate = std::move(resources->allocate)](
                                const cache::PayloadRequest& request) {
        if (std::this_thread::get_id() != model_thread) {
          ++background_copies;
          unprepared_copies += prepared == 0;
        }
        return allocate(request);
      };
      return resources;
    }
  };
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 10);
  const auto copied = [&](PreparedRunner& runner, bool boundary) {
    TextRunnerPool pool(
        std::shared_ptr<PreparedRunner>(std::shared_ptr<void>(), &runner), 2);
    auto request = pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {});
    if (boundary) {
      // A checkpoint inside the prompt, as a waiting peer asks for.
      assert(request.ShareCheckpoint(20) == 20);
      while (!request.prefill_complete()) {
        (void)request.Prefill(64);
        while (request.SnapshotPending())
          std::this_thread::yield();
      }
    } else {
      Prefill(request);
      while (!request.PreparePromptSnapshot())
        std::this_thread::yield();
    }
    const auto token = Generate(request);
    (void)request.Commit();
    return token;
  };
  TextRunnerToken expected = 0;
  for (const bool boundary : {false, true}) {
    PreparedRunner runner;
    expected = copied(runner, boundary);
    assert(runner.prepared > 0 && runner.background_copies > 0 &&
           runner.unprepared_copies == 0);
    // Without its copy the request goes on.
    PreparedRunner refusing;
    refusing.refuse = true;
    assert(copied(refusing, boundary) == expected);
    assert(refusing.background_copies == 0);
  }
}
void ColdAcquireResetsOnce() {
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  const std::vector<TextRunnerToken> prompt{1, 2, 3};
  auto first = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(runner->adapter->Invalidations() == 1);
  auto& state = dynamic_cast<State&>(first->state());
  runner->adapter->Append(state.slot, prompt, prompt);
  (void)first->Commit(prompt, {}, prompt);
  auto second = cache.Acquire(prompt, {}, {}, false, 0, true);
  assert(!second->cache_hit());
  assert(runner->adapter->Invalidations() == 2);
}
void FailedRestoreResetsOnce() {
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 2, 1 << 22, {});
  const std::vector<TextRunnerToken> prompt{1, 2, 3};
  auto source = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(source->state());
  runner->adapter->Append(state.slot, prompt, prompt);
  assert(source->TryReserveSnapshot(source->CaptureBytes(), prompt.size(),
                                    false, SnapshotPurpose::kContinuation, {}));
  assert(source->PublishSnapshot(prompt, source->Capture(), false));
  const auto before = runner->adapter->Invalidations();
  runner->adapter->FailNextTransfer();
  auto failed = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(!failed->cache_hit());
  assert(runner->adapter->Invalidations() == before + 2);
  auto& cold = dynamic_cast<State&>(failed->state());
  runner->adapter->Append(cold.slot, prompt, prompt);
  assert(runner->adapter->RecurrentHash(cold.slot) ==
         runner->adapter->RecurrentHash(state.slot));
}

void FailedPostRestoreStepKeepsTheLeaseCold() {
  // A disk restore can succeed and then fail to build the restored history:
  // RestoredDurable reserves metadata, and a refused reservation leaves the
  // restore flag set while the slot is invalidated. The lease must come back
  // cold - or the caller receives a "restored" lease whose entry has no
  // history and its first capture dereferences null.
  // The adapter forwards to the fixture and arms the ledger fault at the end
  // of a successful restore (Validate): the next reservation along the same
  // path is the one that builds the restored history, so the fault lands
  // after the restore has already reported success.
  class RestoreHookAdapter final : public cache::Adapter {
  public:
    explicit RestoreHookAdapter(std::unique_ptr<FakeAdapter> inner)
        : inner_(std::move(inner)) {}

    void Arm(cache::ResourceLedger& ledger) {
      ledger_ = &ledger;
      armed_.store(true, std::memory_order_release);
    }

    [[nodiscard]] FakeAdapter& fake() const noexcept { return *inner_; }
    [[nodiscard]] cache::Capabilities GetCapabilities() const override {
      return inner_->GetCapabilities();
    }
    [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
        const override {
      return inner_->Components();
    }
    [[nodiscard]] cache::Identity CompatibilityIdentity() const override {
      return inner_->CompatibilityIdentity();
    }
    [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
        cache::MutationGuard& guard) override {
      return inner_->CreateSlot(guard);
    }
    [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
        const cache::Slot& slot) const override {
      return inner_->Positions(slot);
    }
    [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
        const cache::Slot& slot, cache::Rows first,
        cache::Rows end) const override {
      return inner_->PlanPrefill(slot, first, end);
    }
    [[nodiscard]] std::vector<cache::ComponentPosition>
    PrefillCheckpointPositions(const cache::Slot& slot,
                               cache::Rows boundary) const override {
      return inner_->PrefillCheckpointPositions(slot, boundary);
    }
    void BeginRestore(
        cache::Slot& slot,
        std::span<const cache::ComponentPosition> positions) override {
      inner_->BeginRestore(slot, positions);
    }
    [[nodiscard]] cache::Completion CapturePrivate(
        const cache::Slot& slot, cache::ComponentId id,
        std::span<std::byte> bytes, cache::Stream& stream) override {
      return inner_->CapturePrivate(slot, id, bytes, stream);
    }
    [[nodiscard]] cache::Completion CopyRowsOut(
        const cache::Slot& slot, cache::ComponentId id, cache::Rows first,
        cache::Rows end, std::span<std::byte> bytes,
        cache::Stream& stream) override {
      return inner_->CopyRowsOut(slot, id, first, end, bytes, stream);
    }
    [[nodiscard]] std::span<const std::byte> BorrowRowsView(
        const cache::Slot& slot, cache::ComponentId id, cache::Rows first,
        cache::Rows end) const override {
      return inner_->BorrowRowsView(slot, id, first, end);
    }
    [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot& slot,
                                               cache::ComponentId id,
                                               cache::Rows first,
                                               cache::Rows end,
                                               std::span<const std::byte> bytes,
                                               cache::Stream& stream) override {
      return inner_->CopyRowsIn(slot, id, first, end, bytes, stream);
    }
    [[nodiscard]] cache::Completion LoadPrivate(
        cache::Slot& slot, cache::ComponentId id,
        std::span<const std::byte> bytes, cache::Stream& stream) override {
      return inner_->LoadPrivate(slot, id, bytes, stream);
    }
    [[nodiscard]] cache::Completion CapturePrivatePiece(
        const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
        std::span<std::byte> bytes, cache::Stream& stream) override {
      return inner_->CapturePrivatePiece(slot, id, offset, bytes, stream);
    }
    [[nodiscard]] cache::Completion LoadPrivatePiece(
        cache::Slot& slot, cache::ComponentId id, std::size_t offset,
        std::span<const std::byte> bytes, cache::Stream& stream) override {
      return inner_->LoadPrivatePiece(slot, id, offset, bytes, stream);
    }
    [[nodiscard]] bool Validate(
        cache::Slot& slot,
        std::span<const cache::ComponentPosition> positions) override {
      const bool ok = inner_->Validate(slot, positions);
      if (ok && armed_.exchange(false) && ledger_ != nullptr)
        ledger_->FailAfter(cache::LedgerStep::kReserve, 0);
      return ok;
    }
    [[nodiscard]] bool Invalidate(cache::Slot& slot) noexcept override {
      return inner_->Invalidate(slot);
    }

  private:
    std::unique_ptr<FakeAdapter> inner_;
    cache::ResourceLedger* ledger_{};
    std::atomic<bool> armed_{false};
  };
  class HookRunner final : public Runner {
  public:
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      auto inner = std::unique_ptr<FakeAdapter>(
          dynamic_cast<FakeAdapter*>(resources->adapter.release()));
      auto hook = std::make_unique<RestoreHookAdapter>(std::move(inner));
      hook->Arm(ledger);
      resources->adapter = std::move(hook);
      return resources;
    }
    std::unique_ptr<TextRunnerState> BindComponentState(
        cache::Adapter& adapter, cache::Slot& slot) const override {
      auto& hook = dynamic_cast<RestoreHookAdapter&>(adapter);
      return std::make_unique<State>(hook.fake(), slot);
    }
  };
  char pattern[] = "/tmp/superroc-component-restore-flag-test-XXXXXX";
  const std::filesystem::path directory = mkdtemp(pattern);
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .staging_capacity_bytes = 8,
                                        .min_checkpoint_step_tokens = 1};
  std::vector<TextRunnerToken> seed(600);
  std::iota(seed.begin(), seed.end(), 10);
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto first = pool.Acquire(seed);
    Prefill(first);
    (void)Generate(first);
    (void)first.Commit();
  }
  {
    auto runner = std::make_shared<HookRunner>();
    TextRunnerPool pool(runner, 1, disk);
    auto restored = pool.Acquire(seed);
    assert(!restored.cache_hit() && !restored.cache_disk_hit());
    assert(restored.cached_prompt_tokens() == 0);
    // The lease is cold: the whole prompt is new payload, and the captures
    // of a normal serve work on it. A lease that still reported the restore
    // would dereference the entry's null history at the first capture.
    Prefill(restored);
    (void)Generate(restored);
    (void)restored.Commit();
  }
  std::filesystem::remove_all(directory);
}
void RestoreFromBusyBorrowedSource() {
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 2, 1 << 22, {});
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto source = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(source->state());
  runner->adapter->Append(state.slot, prompt, prompt);
  const auto hash = runner->adapter->RecurrentHash(state.slot);
  assert(source->TryReserveSnapshot(source->CaptureBytes(), prompt.size(),
                                    false, SnapshotPurpose::kContinuation, {}));
  std::shared_ptr<const TextRunnerSnapshot> snapshot = source->Capture();
  assert(source->PublishSnapshot(prompt, snapshot, false));
  auto gauges = source->Metrics().ledger;
  assert(gauges.reserved_bytes[static_cast<unsigned>(
             cache::ResourceCategory::kBackingAssigned)] == 320);
  auto peer = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(peer->cached_tokens() == prompt.size());
  auto& restored = dynamic_cast<State&>(peer->state());
  assert(runner->adapter->RecurrentHash(restored.slot) == hash);
  // Reading the prefix neither takes the source execution lease nor forces
  // it to materialize. Subsequent overwrite is still guarded.
  gauges = source->Metrics().ledger;
  assert(gauges.reserved_bytes[static_cast<unsigned>(
             cache::ResourceCategory::kBackingAssigned)] == 320);
  const std::array<cache::Token, 1> next{999};
  runner->adapter->Append(state.slot, next, next);
  gauges = source->Metrics().ledger;
  assert(gauges.reserved_bytes[static_cast<unsigned>(
             cache::ResourceCategory::kBackingAssigned)] == 0);
  assert(runner->adapter->RecurrentHash(restored.slot) == hash);
}
void ColdAssignmentPrefersPreservedSlot() {
  auto runner = std::make_shared<Runner>();
  runner->defer_idle = true;
  ComponentTextCache cache(runner, 2, 1 << 22, {});
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto source = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(source->state());
  runner->adapter->Append(state.slot, prompt, prompt);
  assert(source->TryReserveSnapshot(source->CaptureBytes(), prompt.size(),
                                    false, SnapshotPurpose::kContinuation, {}));
  std::shared_ptr<const TextRunnerSnapshot> snapshot = source->Capture();
  assert(source->PublishSnapshot(prompt, snapshot, false));
  (void)source->Commit(prompt, {}, prompt);
  // Idle streams are unavailable. Replacing the first slot would require
  // foreground preservation; the untouched second slot needs no copy.
  auto unrelated = prompt;
  unrelated.front() = 999;
  auto replacement = cache.Acquire(unrelated, {}, {}, true, 0, false);
  assert(!replacement->cache_hit());
  const auto metrics = replacement->Metrics();
  assert(metrics.spill.foreground_bytes == 0);
  assert(metrics.ledger.reserved_bytes[static_cast<unsigned>(
             cache::ResourceCategory::kBackingAssigned)] == 320);
}
void ImageAfterCachedTextPrefixCaptures() {
  // #584: a request that appends the first image after a cached text-only
  // prefix restores that prefix, whose input identity is empty, and must
  // still capture past the image.
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 2, 1 << 22, {});
  std::vector<TextRunnerToken> text(40);
  std::iota(text.begin(), text.end(), 10);
  {
    auto root = cache.Acquire(text, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(root->state());
    runner->adapter->Append(state.slot, text, text);
    assert(root->TryReserveSnapshot(root->CaptureBytes(), text.size(), false,
                                    SnapshotPurpose::kContinuation, {}));
    std::shared_ptr<const TextRunnerSnapshot> snapshot = root->Capture();
    assert(root->PublishSnapshot(text, snapshot, false));
  }
  auto image = text;
  image.insert(image.end(), {50, 51, 52, 53});
  image.insert(image.end(), 16, 7);
  image.insert(image.end(), {60, 61});
  auto context = std::make_shared<TextPromptContext>();
  context->cache_identity = {1, 2, 3};
  context->cache_prefixes.push_back({44, {}});
  auto cold_runner = std::make_shared<Runner>();
  ComponentTextCache cold_cache(cold_runner, 1, 1 << 22, {});
  std::size_t inherited = text.size();
  for (const bool second_image : {false, true}) {
    if (second_image) {
      // A second image must preserve the first image's prefix identity too.
      image.insert(image.end(), {62, 63, 64, 65});
      context = std::make_shared<TextPromptContext>(*context);
      context->cache_prefixes.push_back({image.size(), {1, 2, 3}});
      context->cache_identity = {4, 5, 6};
      image.insert(image.end(), 16, 8);
      image.insert(image.end(), {70, 71});
    }
    auto lease = cache.Acquire(image, {}, context, true, 0, true);
    assert(lease->cached_tokens() == inherited);
    auto& state = dynamic_cast<State&>(lease->state());
    const auto suffix = std::span(image).subspan(inherited);
    runner->adapter->Append(state.slot, suffix, suffix);
    const auto hash = runner->adapter->RecurrentHash(state.slot);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), image.size(), false,
                                     SnapshotPurpose::kContinuation, {}));
    std::shared_ptr<const TextRunnerSnapshot> snapshot = lease->Capture();
    assert(lease->PublishSnapshot(image, snapshot, false));

    // Model the retry after discarding a cancelled assistant: the image prompt
    // is unchanged and only a short text suffix is appended. Keep the source
    // lease active so the retry must restore a checkpoint in the other slot.
    auto retry_prompt = image;
    retry_prompt.push_back(99);
    auto retry = cache.Acquire(retry_prompt, {}, context, true, 0, true);
    assert(retry->cached_tokens() == image.size());
    assert(retry->restored_snapshot_bytes() > 0);
    auto& restored = dynamic_cast<State&>(retry->state());
    assert(runner->adapter->RecurrentHash(restored.slot) == hash);
    // Executing the suffix reads target/draft rows too; private state alone
    // cannot establish that those payloads were restored correctly.
    const auto tail = std::span(retry_prompt).last(1);
    runner->adapter->Append(state.slot, tail, tail);
    runner->adapter->Append(restored.slot, tail, tail);
    auto cold = cold_cache.Acquire(retry_prompt, {}, context, true, 0, true);
    assert(cold->cached_tokens() == 0);
    auto& cold_state = dynamic_cast<State&>(cold->state());
    cold_runner->adapter->Append(cold_state.slot, retry_prompt, retry_prompt);
    const auto expected = cold_runner->adapter->RecurrentHash(cold_state.slot);
    assert(runner->adapter->RecurrentHash(state.slot) == expected);
    assert(runner->adapter->RecurrentHash(restored.slot) == expected);
    inherited = image.size();
  }

  // Image placeholders alone cannot establish a reusable multimodal prefix.
  // Changing the first image permits only the original text checkpoint.
  auto changed = std::make_shared<TextPromptContext>();
  changed->cache_identity = {9, 9, 9};
  changed->cache_prefixes.push_back({44, {}});
  auto replacement = cache.Acquire(image, {}, changed, true, 0, true);
  assert(replacement->cached_tokens() == text.size());
}
void CancelledPrefillKeepsCompletedSteps() {
  // A prefill cancelled between steps keeps the frontier it reached as a live
  // prefix (#486, #491), including on the component path Flash-Next uses.
  for (const bool partial : {false, true}) {
    auto runner = std::make_shared<Runner>();
    runner->partial = partial;
    TextRunnerPool pool(runner, 1);
    std::vector<TextRunnerToken> prompt(40);
    std::iota(prompt.begin(), prompt.end(), 10);
    auto request = pool.Acquire(prompt, {}, [] { return false; }, {}, true, 0);
    assert(request.Prefill(16).consumed_tokens == 16);
    (void)request.Cancel();
    prompt.push_back(99);
    auto resend = pool.Acquire(prompt, {}, {}, {}, true, 0);
    assert(resend.cached_prompt_tokens() == (partial ? 16 : 0));
    resend.Invalidate();
  }
}
void PrefillLookaheadReachesTheNextFrontier() {
  class LookaheadRunner final : public Runner {
  public:
    struct Step {
      std::size_t frontier, end;
    };
    mutable std::vector<Step> steps;
    mutable const TextRunnerState* state{};
    TextPrefillStep Prefill(TextRunnerState& state,
                            std::span<const TextRunnerToken> prompt,
                            std::size_t offset,
                            std::size_t budget) const override {
      const auto ahead = state.prefill_lookahead();
      assert(ahead.empty() || ahead.data() == prompt.data() + prompt.size());
      steps.push_back({prompt.size(), prompt.size() + ahead.size()});
      this->state = &state;
      return Runner::Prefill(state, prompt, offset, budget);
    }
  };
  auto runner = std::make_shared<LookaheadRunner>();
  TextRunnerPool pool(runner, 1);
  std::vector<TextRunnerToken> prompt(4000);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto request = pool.Acquire(prompt);
  while (!request.Prefill(1024).decode_ready) {
  }
  assert(runner->state && runner->state->prefill_lookahead().empty());
  // A grid checkpoint splits the prompt; every step looks ahead exactly to
  // the frontier after its own.
  assert(runner->steps.front().frontier < prompt.size());
  for (std::size_t i = 0; i < runner->steps.size(); ++i) {
    const auto [frontier, end] = runner->steps[i];
    auto next = prompt.size();
    for (std::size_t j = i + 1; j < runner->steps.size(); ++j)
      if (runner->steps[j].frontier > frontier) {
        next = runner->steps[j].frontier;
        break;
      }
    assert(end == (frontier == prompt.size() ? frontier : next));
  }
}
void BackingPreparationFollowsCaptures() {
  class PrepareRunner final : public Runner {
  public:
    mutable std::size_t unfinished{}, preparations{}, next_tokens{};
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      const auto allocate = resources->allocate;
      resources->allocate = [this, allocate](const auto& request) {
        auto buffer = allocate(request);
        ++unfinished;
        buffer.finish = [this, finish = buffer.finish] {
          auto payload = finish();
          --unfinished;
          return payload;
        };
        buffer.borrow = [this, borrow = buffer.borrow](auto& lease, auto rows) {
          auto payload = borrow(lease, rows);
          --unfinished;
          return payload;
        };
        return buffer;
      };
      resources->prepare_prefill = [this](std::size_t tokens) {
        assert(unfinished == 0 && tokens != 0);
        next_tokens = tokens;
        ++preparations;
      };
      return resources;
    }
    TextPrefillStep Prefill(TextRunnerState& state,
                            std::span<const TextRunnerToken> prompt,
                            std::size_t offset,
                            std::size_t budget) const override {
      assert(next_tokens == std::min(prompt.size() - offset, budget));
      next_tokens = 0;
      return Runner::Prefill(state, prompt, offset, budget);
    }
  };
  auto runner = std::make_shared<PrepareRunner>();
  TextRunnerPool pool(runner, 1);
  for (const std::size_t size : {256, 600, 601}) {
    const std::vector<TextRunnerToken> prompt(size, 8);
    auto request = pool.Acquire(prompt);
    const auto before = runner->preparations;
    while (!request.Prefill(512).decode_ready) {
    }
    assert(runner->preparations > before);
    (void)request.Commit();
    const auto prepared = runner->preparations;
    auto cached = pool.Acquire(prompt);
    assert(cached.cached_prompt_tokens() == prompt.size());
    assert(cached.Prefill(512).consumed_tokens == 0);
    assert(runner->preparations == prepared);
    cached.Invalidate();
  }
}

void CompletedCancelledPromptGetsARetrySnapshot() {
  auto runner = std::make_shared<Runner>();
  runner->partial = true;
  runner->in_pass = true;
  TextRunnerPool pool(runner, 1);
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 10);
  {
    auto cancelled = pool.Acquire(prompt, {}, {}, {}, true, 35);
    assert(cancelled.Prefill(64).decode_ready);
    // Cancellation keeps the live prompt at 40 and an immutable fallback at
    // 35, without starting a complete-prompt capture.
    (void)cancelled.Cancel();
  }
  auto resumed = pool.Acquire(prompt, {}, {}, {}, true, 35);
  assert(resumed.cached_prompt_tokens() == prompt.size());
  const auto expected = Generate(resumed);
  assert(resumed.Commit().snapshot_bytes > 0);
  // Replace the execution slot so only immutable checkpoints can serve retry.
  auto unrelated = prompt;
  unrelated.front() = 999;
  auto replacement = pool.Acquire(unrelated, {}, {}, {}, true, 35);
  Prefill(replacement);
  (void)replacement.Commit();
  auto replay = pool.Acquire(prompt, {}, {}, {}, true, 35);
  assert(replay.cached_prompt_tokens() == prompt.size());
  assert(Generate(replay) == expected);
  replay.Invalidate();
}

void ColdAssignmentKeepsLiveFrontiers() {
  // No checkpoints are borrowed, so every slot has completed preservation.
  // Requests that cannot continue a frontier take the empty slot, then the
  // least recently used one, so the generated reply stays live (#562).
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 2, 1 << 22, {});
  const auto turn = [&](const std::vector<TextRunnerToken>& tokens) {
    auto lease = cache.Acquire(tokens, {}, {}, true, 0, true);
    const auto live = lease->cache_hit() && !lease->restored_snapshot_bytes();
    const auto cached = lease->cached_tokens();
    auto& state = dynamic_cast<State&>(lease->state());
    const auto tail = std::span(tokens).subspan(cached);
    runner->adapter->Append(state.slot, tail, tail);
    (void)lease->Commit({}, {}, tokens);
    return live ? cached : 0;
  };
  std::vector<TextRunnerToken> conversation(12, 7);
  (void)turn(conversation);
  for (const TextRunnerToken other : {100, 101}) {
    (void)turn(std::vector<TextRunnerToken>(12, other));
    const auto frontier = conversation.size();
    conversation.push_back(8);
    assert(turn(conversation) == frontier);
  }
}
void FailedLiveFrontierIndexKeepsReplyAndSlot() {
  // Indexing the live frontier reserves metadata. When that reservation
  // fails the finished reply must still commit, and the session must stay
  // usable: the next turn starts without a live frontier.
  class LedgerRunner final : public Runner {
  public:
    mutable cache::ResourceLedger* cache_ledger{};
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      cache_ledger = &ledger;
      return Runner::CreateComponentCacheResources(ledger, ram);
    }
  };
  auto runner = std::make_shared<LedgerRunner>();
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  std::vector<TextRunnerToken> conversation(12, 7);
  auto first = cache.Acquire(conversation, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(first->state());
  runner->adapter->Append(state.slot, conversation, conversation);
  assert(runner->cache_ledger);
  runner->cache_ledger->FailAfter(cache::LedgerStep::kReserve, 0);
  bool committed = false;
  try {
    (void)first->Commit({}, {}, conversation);
    committed = true;
  } catch (...) {
  }
  runner->cache_ledger->ClearFaults();
  assert(committed && "a failed live frontier index failed the reply");
  conversation.push_back(8);
  std::unique_ptr<ComponentTextCache::Lease> second;
  try {
    second = cache.Acquire(conversation, {}, {}, true, 0, true);
  } catch (const cache::SlotBusy&) {
  }
  assert(second && "a failed live frontier index left the session busy");
  assert(!second->cache_hit());
  auto& resumed = dynamic_cast<State&>(second->state());
  runner->adapter->Append(resumed.slot, conversation, conversation);
  (void)second->Commit({}, {}, conversation);
}
void ColdSideRequestsKeepPreservedDeepFrontier() {
  auto runner = std::make_shared<Runner>();
  runner->defer_idle = true;
  ComponentTextCache cache(runner, 2, 1 << 22, {});
  std::vector<TextRunnerToken> conversation(4096);
  std::iota(conversation.begin(), conversation.end(), 10);
  {
    auto source = cache.Acquire(conversation, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(source->state());
    const auto prefix = std::span(conversation).first(4088);
    runner->adapter->Append(state.slot, prefix, prefix);
    assert(source->TryReserveSnapshot(source->CaptureBytes(), prefix.size(),
                                      false, SnapshotPurpose::kContinuation,
                                      prefix));
    auto snapshot = source->Capture();
    assert(snapshot);
    assert(source->PublishSnapshot({prefix.begin(), prefix.end()},
                                   std::move(snapshot), false));
    // Deterministically finish preservation. A faster idle worker must not
    // remove the only protection of this live reply against short traffic.
    runner->adapter->GuardRows(state.slot, cache::testing::kTarget, 0,
                               prefix.size());
    runner->adapter->GuardRows(state.slot, cache::testing::kDraft, 0,
                               prefix.size());
    assert(source->Metrics().ledger.reserved_bytes[static_cast<unsigned>(
               cache::ResourceCategory::kBackingAssigned)] == 0);
    const auto reply = std::span(conversation).last(8);
    runner->adapter->Append(state.slot, reply, reply);
    (void)source->Commit({}, {}, conversation);
  }
  for (const TextRunnerToken code : {100, 101, 102}) {
    const std::vector<TextRunnerToken> short_prompt(12, code);
    auto side = cache.Acquire(short_prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(side->state());
    runner->adapter->Append(state.slot, short_prompt, short_prompt);
    (void)side->Commit({}, {}, short_prompt);
  }
  auto resumed = cache.Acquire(conversation, {}, {}, true, 0, true);
  assert(resumed->cached_tokens() == conversation.size() &&
         !resumed->restored_snapshot_bytes() &&
         "short side requests evicted a preserved deep live frontier");
}
void ReuseAndBranches() {
  auto runner = std::make_shared<Runner>();
  TextRunnerPool pool(runner, 2);
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto initial = pool.Acquire(prompt);
  Prefill(initial);
  const auto token = Generate(initial);
  assert(initial.Commit().snapshot_bytes > 0);
  auto retry = pool.Acquire(prompt);
  assert(retry.cached_prompt_tokens() == prompt.size());
  assert(retry.cache_restore_bytes() > 0);
  assert(Generate(retry) == token);
  auto peer = pool.Acquire(prompt);
  assert(peer.cached_prompt_tokens() == prompt.size());
  assert(Generate(peer) == token);
  (void)peer.Commit();
  (void)retry.Commit();
  runner->adapter->FailNextTransfer();
  auto failed_restore = pool.Acquire(prompt);
  assert(!failed_restore.cache_hit());
  Prefill(failed_restore);
  assert(Generate(failed_restore) == token);
  failed_restore.Invalidate();
  auto history = prompt;
  history.push_back(token);
  auto continued = pool.Acquire(history);
  assert(continued.cached_prompt_tokens() == history.size());
  assert(continued.cache_restore_bytes() == 0);
  (void)continued.Cancel();
  history.back() += 1;
  auto edit = pool.Acquire(history);
  assert(edit.cached_prompt_tokens() == prompt.size());
  Prefill(edit);
  const auto edited = Generate(edit);
  (void)edit.Commit();
  auto cold = pool.Acquire(history, sampling::SamplingConfig{}, {}, {}, false);
  assert(!cold.cache_hit());
  Prefill(cold);
  assert(Generate(cold) == edited);
  cold.Invalidate();
}
void EditBoundariesSurviveActualBackingPressure() {
  auto runner = std::make_shared<Runner>();
  runner->private_blocks = 4;
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  const auto capture = [](auto& lease, const auto& tokens,
                          SnapshotPurpose purpose) {
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), tokens.size(),
                                     false, purpose, {}));
    assert(lease->PublishSnapshot(tokens, lease->Capture(), false));
  };
  for (TextRunnerToken family = 100; family < 104; ++family) {
    std::vector<TextRunnerToken> tokens(12, family);
    auto lease = cache.Acquire(tokens, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, tokens, tokens);
    capture(lease, tokens, SnapshotPurpose::kContinuation);
    (void)lease->Commit({}, {}, tokens);
  }
  std::vector<TextRunnerToken> prompt(12);
  std::iota(prompt.begin(), prompt.end(), 1);
  {
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    for (std::size_t end : {4U, 8U, 12U}) {
      const auto piece = std::span(prompt).subspan(end - 4, 4);
      runner->adapter->Append(state.slot, piece, piece);
      std::vector<TextRunnerToken> prefix(prompt.begin(), prompt.begin() + end);
      capture(lease, prefix,
              end == prompt.size() ? SnapshotPurpose::kContinuation
                                   : SnapshotPurpose::kHistory);
    }
    (void)lease->Commit({}, {}, prompt);
  }
  for (std::size_t edit : {5U, 9U}) {
    auto branch = prompt;
    branch[edit] += 1000;
    auto lease = cache.Acquire(branch, {}, {}, true, 0, true);
    const auto cached = edit < 8 ? 4U : 8U;
    assert(lease->cached_tokens() == cached);
    auto& state = dynamic_cast<State&>(lease->state());
    const auto tail = std::span(branch).subspan(cached);
    runner->adapter->Append(state.slot, tail, tail);
    const auto restored_hash = runner->adapter->RecurrentHash(state.slot);
    auto cold_runner = std::make_shared<Runner>();
    ComponentTextCache cold(cold_runner, 1, 1 << 22, {});
    auto control = cold.Acquire(branch, {}, {}, false, 0, true);
    auto& control_state = dynamic_cast<State&>(control->state());
    cold_runner->adapter->Append(control_state.slot, branch, branch);
    assert(restored_hash ==
           cold_runner->adapter->RecurrentHash(control_state.slot));
  }
}
void ReusedConversationOutlivesOneUseRequests() {
  // Backing holds three private states. A continued conversation keeps its
  // latest boundary while newer one-use requests replace each other.
  auto runner = std::make_shared<Runner>();
  runner->private_blocks = 3;
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  const auto turn = [&](const std::vector<TextRunnerToken>& tokens) {
    auto lease = cache.Acquire(tokens, {}, {}, true, 0, true);
    const auto cached = lease->cached_tokens();
    auto& state = dynamic_cast<State&>(lease->state());
    const auto tail = std::span(tokens).subspan(cached);
    runner->adapter->Append(state.slot, tail, tail);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), tokens.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     {}));
    assert(lease->PublishSnapshot(tokens, lease->Capture(), false));
    (void)lease->Commit({}, {}, tokens);
    return cached;
  };
  std::vector<TextRunnerToken> conversation(12, 7);
  assert(turn(conversation) == 0);
  conversation.resize(16, 8);
  assert(turn(conversation) == 12);
  for (TextRunnerToken other = 100; other < 103; ++other)
    assert(turn(std::vector<TextRunnerToken>(12, other)) == 0);
  conversation.push_back(9);
  assert(turn(conversation) == 16);
}
void RestartAndCorruption() {
  char pattern[] = "/tmp/superroc-component-serving-test-XXXXXX";
  const std::filesystem::path directory = mkdtemp(pattern);
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .staging_capacity_bytes = 7};
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13, 14, 15, 16, 17, 18};
  TextRunnerToken token;
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto first = pool.Acquire(prompt);
    Prefill(first);
    token = Generate(first);
    (void)first.Commit();
  }
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto retry = pool.Acquire(prompt);
    assert(retry.cache_disk_hit());
    assert(retry.cached_prompt_tokens() == prompt.size());
    assert(Generate(retry) == token);
    (void)retry.Commit();
  }
  for (const auto& kind : {"chunks", "private"}) {
    for (const auto& file :
         std::filesystem::directory_iterator(directory / "v2" / kind)) {
      std::fstream bytes(file.path(),
                         std::ios::in | std::ios::out | std::ios::binary);
      char byte;
      bytes.read(&byte, 1);
      byte ^= 0x5a;
      bytes.seekp(0);
      bytes.write(&byte, 1);
    }
  }
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto corrupted = pool.Acquire(prompt);
    assert(!corrupted.cache_hit());
    Prefill(corrupted);
    assert(Generate(corrupted) == token);
    corrupted.Invalidate();
  }
  std::filesystem::remove_all(directory);
}
void FailedCaptureKeepsPublishedBoundary() {
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  std::vector<TextRunnerToken> prompt(42);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(lease->state());
  runner->adapter->Append(state.slot, std::span(prompt).first(40),
                          std::span(prompt).first(40));
  const auto hash = runner->adapter->RecurrentHash(state.slot);
  assert(lease->TryReserveSnapshot(lease->CaptureBytes(), 40, false,
                                   SnapshotPurpose::kContinuation, {}));
  std::shared_ptr<const TextRunnerSnapshot> snapshot = lease->Capture();
  assert(lease->PublishSnapshot({prompt.begin(), prompt.begin() + 40}, snapshot,
                                false));
  snapshot.reset();
  runner->adapter->Append(state.slot, std::span(prompt).last(2),
                          std::span(prompt).last(2));
  assert(lease->TryReserveSnapshot(lease->CaptureBytes(), 42, false,
                                   SnapshotPurpose::kContinuation, {}));
  runner->adapter->FailNextTransfer();
  bool failed = false;
  try {
    (void)lease->Capture();
  } catch (const std::runtime_error&) {
    failed = true;
  }
  assert(failed);
  lease->Invalidate();
  auto restored =
      cache.Acquire(std::span(prompt).first(40), {}, {}, true, 0, true);
  assert(restored->cached_tokens() == 40);
  auto& restored_state = dynamic_cast<State&>(restored->state());
  assert(runner->adapter->RecurrentHash(restored_state.slot) == hash);
}
// An omitted token span has the same meaning for all in-pass captures.
void GridReservationUsesBoundaryPrefix() {
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13};
  const auto prefix = std::span(prompt).first(2);
  for (const bool explicit_tokens : {true, false}) {
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, prefix, prefix);
    assert(lease->TryReserveGridSnapshot(
        lease->CaptureBytes(), prefix.size(), SnapshotPurpose::kHistory,
        explicit_tokens ? prefix : std::span<const TextRunnerToken>{}));
    std::shared_ptr<const TextRunnerSnapshot> snapshot = lease->CaptureGrid();
    assert(lease->PublishGridSnapshot({prefix.begin(), prefix.end()},
                                      std::move(snapshot)));
    lease->Invalidate();
    auto restored = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(restored->cached_tokens() == prefix.size());
    restored->Invalidate();
  }
}

// Dual in-pass capture slots: reserve/capture/
// publish both, a refused second reservation leaves the stable slot alone,
// and a P payload-byte mismatch skips only the P snapshot.
void DualInPassReservationAndPublish() {
  std::vector<TextRunnerToken> prompt(300);
  std::iota(prompt.begin(), prompt.end(), 10);
  const std::size_t fed = 100, p = 128, s = 200;
  {
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, std::span(prompt).first(fed),
                            std::span(prompt).first(fed));
    const auto bytes_p = lease->CaptureBytes(p);
    const auto bytes_s = lease->CaptureBytes(s);
    assert(bytes_p > 0 && bytes_s > 0);
    // Reserve S first, then P; publish ascending.
    assert(lease->TryReserveSnapshot(bytes_s, s, false,
                                     SnapshotPurpose::kContinuation,
                                     {prompt.begin(), prompt.begin() + s}));
    assert(
        lease->TryReserveSecondSnapshot(bytes_p, p, SnapshotPurpose::kHistory,
                                        {prompt.begin(), prompt.begin() + p}));
    // Captures read the live frontier: reach each boundary before capturing
    // it, as the in-pass BoundaryScope exposes the frozen view.
    runner->adapter->Append(state.slot, std::span(prompt).subspan(fed, p - fed),
                            std::span(prompt).subspan(fed, p - fed));
    std::shared_ptr<const TextRunnerSnapshot> first = lease->CaptureSecond();
    runner->adapter->Append(state.slot, std::span(prompt).subspan(p, s - p),
                            std::span(prompt).subspan(p, s - p));
    std::shared_ptr<const TextRunnerSnapshot> second = lease->Capture();
    assert(first && second);
    assert(lease->PublishSecondSnapshot({prompt.begin(), prompt.begin() + p},
                                        first, false));
    assert(lease->PublishSnapshot({prompt.begin(), prompt.begin() + s}, second,
                                  false));
    lease->Invalidate();
    auto at_p = cache.Acquire({prompt.begin(), prompt.begin() + p}, {}, {},
                              true, 0, true);
    assert(at_p->cached_tokens() == p);
    at_p->Invalidate();
    auto at_s = cache.Acquire({prompt.begin(), prompt.begin() + s}, {}, {},
                              true, 0, true);
    assert(at_s->cached_tokens() == s);
    at_s->Invalidate();
  }
  {
    // A refused second reservation never disturbs S: an over-budget P with
    // no disk queue is refused while S captures and publishes as today.
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, std::span(prompt).first(fed),
                            std::span(prompt).first(fed));
    const auto bytes_s = lease->CaptureBytes(s);
    assert(lease->TryReserveSnapshot(bytes_s, s, false,
                                     SnapshotPurpose::kContinuation,
                                     {prompt.begin(), prompt.begin() + s}));
    assert(!lease->TryReserveSecondSnapshot(
        (1 << 22) + 1, p, SnapshotPurpose::kHistory,
        {prompt.begin(), prompt.begin() + p}));
    runner->adapter->Append(state.slot, std::span(prompt).subspan(fed, s - fed),
                            std::span(prompt).subspan(fed, s - fed));
    std::shared_ptr<const TextRunnerSnapshot> only = lease->Capture();
    assert(only);
    assert(lease->PublishSnapshot({prompt.begin(), prompt.begin() + s}, only,
                                  false));
    lease->Invalidate();
    auto at_s = cache.Acquire({prompt.begin(), prompt.begin() + s}, {}, {},
                              true, 0, true);
    assert(at_s->cached_tokens() == s);
    at_s->Invalidate();
  }
  {
    // A P payload whose bytes differ from its reservation skips only P;
    // S still publishes and restores.
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, std::span(prompt).first(fed),
                            std::span(prompt).first(fed));
    const auto bytes_p = lease->CaptureBytes(p);
    const auto bytes_s = lease->CaptureBytes(s);
    assert(lease->TryReserveSnapshot(bytes_s, s, false,
                                     SnapshotPurpose::kContinuation,
                                     {prompt.begin(), prompt.begin() + s}));
    assert(lease->TryReserveSecondSnapshot(
        bytes_p / 2 + 1, p, SnapshotPurpose::kHistory,
        {prompt.begin(), prompt.begin() + p}));
    runner->adapter->Append(state.slot, std::span(prompt).subspan(fed, p - fed),
                            std::span(prompt).subspan(fed, p - fed));
    std::shared_ptr<const TextRunnerSnapshot> first = lease->CaptureSecond();
    runner->adapter->Append(state.slot, std::span(prompt).subspan(p, s - p),
                            std::span(prompt).subspan(p, s - p));
    std::shared_ptr<const TextRunnerSnapshot> second = lease->Capture();
    assert(first && second);
    assert(first->PayloadBytes() != bytes_p / 2 + 1);
    lease->SkipSnapshot(SnapshotEventReason::kByteCapacity, bytes_p / 2 + 1, p);
    assert(lease->PublishSnapshot({prompt.begin(), prompt.begin() + s}, second,
                                  false));
    lease->Invalidate();
    auto at_s = cache.Acquire({prompt.begin(), prompt.begin() + s}, {}, {},
                              true, 0, true);
    assert(at_s->cached_tokens() == s);
    at_s->Invalidate();
  }
}
void BackingPressureKeepsSharedPrefix(bool capacity_check = false) {
  struct PressureRunner final : Runner {
    bool capacity_check{};
    mutable std::size_t inherited_boundary{}, recopied_prefixes{},
        rejected_plans{}, failed_allocations{};
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->allocate = [this, allocate = std::move(resources->allocate)](
                                const cache::PayloadRequest& request) {
        if (request.category == cache::ResourceCategory::kBackingAssigned &&
            request.first < inherited_boundary)
          ++recopied_prefixes;
        try {
          return allocate(request);
        } catch (const cache::ResourceExhausted&) {
          ++failed_allocations;
          throw;
        }
      };
      if (capacity_check)
        resources->can_capture = [this, &ledger](auto payloads) {
          const bool needs_private =
              std::ranges::any_of(payloads, [](const auto& payload) {
                return payload.category ==
                       cache::ResourceCategory::kPrivateState;
              });
          const bool fits = !needs_private ||
                            !ledger.Snapshot().bytes[static_cast<std::size_t>(
                                cache::ResourceCategory::kPrivateState)];
          rejected_plans += !fits;
          return fits;
        };
      return resources;
    }
  };
  auto runner = std::make_shared<PressureRunner>();
  runner->capacity_check = capacity_check;
  // The next private frontier cannot fit until the old checkpoint is evicted.
  runner->private_blocks = 1;
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  std::vector<TextRunnerToken> prompt(80);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(lease->state());
  runner->adapter->Append(state.slot, std::span(prompt).first(64),
                          std::span(prompt).first(64));
  assert(lease->TryReserveSnapshot(lease->CaptureBytes(), 64, false,
                                   SnapshotPurpose::kContinuation, {}));
  assert(lease->PublishSnapshot({prompt.begin(), prompt.begin() + 64},
                                lease->Capture(), false));
  runner->inherited_boundary = 64;
  runner->adapter->Append(state.slot, std::span(prompt).subspan(64),
                          std::span(prompt).subspan(64));
  const auto hash = runner->adapter->RecurrentHash(state.slot);
  assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(), false,
                                   SnapshotPurpose::kContinuation, {}));
  assert(lease->PublishSnapshot(prompt, lease->Capture(), false));
  assert(!runner->recopied_prefixes);
  if (capacity_check)
    assert(runner->rejected_plans && !runner->failed_allocations);
  else
    assert(runner->failed_allocations);
  assert(!lease->HasSnapshotFor(std::span(prompt).first(64)));
  lease->Invalidate();
  auto restored = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(restored->cached_tokens() == prompt.size());
  auto& restored_state = dynamic_cast<State&>(restored->state());
  assert(runner->adapter->RecurrentHash(restored_state.slot) == hash);
}
void FragmentedBackingKeepsCompletePrompt() {
  struct FragmentedRunner final : Runner {
    mutable std::size_t failed_allocations{};
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      struct Pool {
        std::array<cache::ResourceCharge, 6> pages;
        std::array<cache::ResourceCharge, 2> occupied;
        std::shared_ptr<std::array<std::byte, 96>> data =
            std::make_shared<std::array<std::byte, 96>>();
      };
      auto pool = std::make_shared<Pool>();
      for (auto& page : pool->pages)
        page =
            ledger.Reserve(cache::ResourceCategory::kBackingFree, 16).Convert();
      for (std::size_t i = 0; i < pool->occupied.size(); ++i)
        pool->occupied[i] =
            pool->pages[2 + 2 * i]
                .ReserveBacking(cache::ResourceCategory::kPrivateState)
                .Convert();
      // Free runs have sizes 32, 16, 16. Two 16-byte row captures followed
      // by the 32-byte state cannot fit with first-fit allocation, despite
      // sufficient total space. The existing occupied pages cannot be evicted.
      resources->owner = pool;
      resources->allocate = [this, pool](const cache::PayloadRequest& request) {
        const auto count = (request.bytes + 15) / 16;
        const auto first =
            cache::ResourceCharge::FindFreeBacking(pool->pages, count);
        if (first == pool->pages.size()) {
          ++failed_allocations;
          throw cache::ResourceExhausted();
        }
        auto reservation = std::make_shared<cache::ResourceReservation>(
            cache::ResourceCharge::ReserveBacking(
                std::span(pool->pages).subspan(first, count),
                request.category));
        auto bytes = std::span(*pool->data).subspan(first * 16, count * 16);
        auto owner = std::shared_ptr<const void>(pool->data, bytes.data());
        return ComponentCaptureBuffer{bytes,
                                      [reservation, owner] {
                                        return cache::Payload::Committed(
                                            reservation->Convert(), owner);
                                      },
                                      pool->data.get(),
                                      {}};
      };
      return resources;
    }
  };
  auto runner = std::make_shared<FragmentedRunner>();
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13};
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(lease->state());
  runner->adapter->Append(state.slot, prompt, prompt);
  const auto hash = runner->adapter->RecurrentHash(state.slot);
  assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(), false,
                                   SnapshotPurpose::kContinuation, {}));
  std::unique_ptr<TextRunnerSnapshot> snapshot;
  try {
    snapshot = lease->Capture();
  } catch (const cache::ResourceExhausted&) {
  }
  assert(snapshot && "fragmented backing rejected a complete prompt");
  assert(lease->PublishSnapshot(prompt, std::move(snapshot), false));
  assert(!runner->failed_allocations);
  lease->Invalidate();
  auto restored = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(restored->cached_tokens() == prompt.size());
  auto& restored_state = dynamic_cast<State&>(restored->state());
  assert(runner->adapter->RecurrentHash(restored_state.slot) == hash);
  const TextRunnerToken next = 99;
  runner->adapter->Append(restored_state.slot, {&next, 1}, {&next, 1});
}
void DiskBudgetEvictsAnUnpinnedConversation() {
  char pattern[] = "/tmp/superroc-component-budget-test-XXXXXX";
  const std::filesystem::path directory = mkdtemp(pattern);
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1024,
                                        .staging_capacity_bytes = 7};
  const std::vector<TextRunnerToken> first{10, 11, 12, 13, 14, 15, 16, 17, 18};
  auto second = first;
  second.front() = 999;
  for (const auto& prompt : {first, second}) {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto request = pool.Acquire(prompt);
    Prefill(request);
    (void)Generate(request);
    assert(request.Commit().disk_queued_bytes > 0);
  }
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto retained = pool.Acquire(second);
    assert(retained.cache_disk_hit());
    retained.Invalidate();
    auto evicted = pool.Acquire(first);
    assert(!evicted.cache_hit());
    evicted.Invalidate();
  }
  std::filesystem::remove_all(directory);
}
std::uintmax_t ManagedBytes(const std::filesystem::path& directory) {
  std::uintmax_t bytes{};
  for (const auto& file :
       std::filesystem::recursive_directory_iterator(directory / "v2"))
    if (file.is_regular_file())
      bytes += file.file_size();
  return bytes;
}
void LoweredDiskBudgetEvictsOldestAtStartup() {
  char pattern[] = "/tmp/superroc-component-lowered-budget-test-XXXXXX";
  const std::filesystem::path directory = mkdtemp(pattern);
  TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                  .capacity_bytes = 1 << 20,
                                  .staging_capacity_bytes = 7};
  const std::vector<TextRunnerToken> first{10, 11, 12, 13, 14, 15, 16, 17, 18};
  auto second = first;
  second.front() = 999;
  for (const auto& prompt : {first, second}) {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto request = pool.Acquire(prompt);
    Prefill(request);
    (void)Generate(request);
    assert(request.Commit().disk_queued_bytes > 0);
  }
  // Restarting below the retained bytes keeps the budget's meaning: the
  // oldest conversation leaves at startup instead of failing to start.
  disk.capacity_bytes = ManagedBytes(directory) - 1;
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    assert(ManagedBytes(directory) <= disk.capacity_bytes);
    auto retained = pool.Acquire(second);
    assert(retained.cache_disk_hit());
    retained.Invalidate();
    auto evicted = pool.Acquire(first);
    assert(!evicted.cache_hit());
    evicted.Invalidate();
  }
  std::filesystem::remove_all(directory);
}
void OrphansLeaveBeforeCheckpoints() {
  char pattern[] = "/tmp/superroc-component-orphan-test-XXXXXX";
  const std::filesystem::path directory = mkdtemp(pattern);
  TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                  .capacity_bytes = 1 << 20,
                                  .staging_capacity_bytes = 7};
  const std::vector<TextRunnerToken> first{10, 11, 12, 13, 14, 15, 16, 17, 18};
  auto second = first;
  second.front() = 999;
  for (const auto& prompt : {first, second}) {
    TextRunnerPool pool(std::make_shared<Runner>(), 1, disk);
    auto request = pool.Acquire(prompt);
    Prefill(request);
    (void)Generate(request);
    assert(request.Commit().disk_queued_bytes > 0);
  }
  // A crash left an unreferenced chunk that pushes the directory over a budget
  // the referenced checkpoints still fit; reclaiming it must suffice.
  disk.capacity_bytes = ManagedBytes(directory);
  const auto orphan = directory / "v2/chunks" / (std::string(32, 'f') + ".bin");
  std::ofstream(orphan, std::ios::binary) << std::string(4096, 'x');
  {
    TextRunnerPool pool(std::make_shared<Runner>(), 1, disk);
    assert(!std::filesystem::exists(orphan));
    assert(ManagedBytes(directory) <= disk.capacity_bytes);
    for (const auto& prompt : {first, second}) {
      auto restored = pool.Acquire(prompt);
      assert(restored.cache_disk_hit());
      restored.Invalidate();
    }
  }
  std::filesystem::remove_all(directory);
}
void StagingIsInternal() {
  char pattern[] = "/tmp/superroc-component-staging-test-XXXXXX";
  const std::filesystem::path directory = mkdtemp(pattern);
  // The legacy option is ignored: even a value below one four-byte row
  // still writes and restores through the internal staging buffer.
  TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                  .capacity_bytes = 1 << 20,
                                  .staging_capacity_bytes = 3};
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13, 14, 15, 16, 17, 18};
  {
    TextRunnerPool pool(std::make_shared<Runner>(), 1, disk);
    auto request = pool.Acquire(prompt);
    Prefill(request);
    (void)Generate(request);
    assert(request.Commit().disk_queued_bytes > 0);
  }
  {
    TextRunnerPool pool(std::make_shared<Runner>(), 1, disk);
    auto restored = pool.Acquire(prompt);
    assert(restored.cache_disk_hit());
    restored.Invalidate();
  }
  std::filesystem::remove_all(directory);
}
void StagingCountsAgainstRamCeiling() {
  class CeilingRunner final : public Runner {
  public:
    mutable std::size_t committed{};
    TextRunnerResourceClaim ResourceClaim() const override {
      auto claim = Runner::ResourceClaim();
      claim.retained_snapshot_capacity_bytes = 2 << 20;
      claim.retained_snapshot_ceiling_bytes = 4 << 20;
      return claim;
    }
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->commit_backing = [this](std::size_t budget) {
        committed = budget;
      };
      return resources;
    }
  };
  char pattern[] = "/tmp/superroc-component-ceiling-test-XXXXXX";
  const std::filesystem::path directory = mkdtemp(pattern);
  // Pinned staging and RAM share the ceiling: an explicit 4 MiB beside the
  // internal 1 MiB of staging commits 3 MiB, whatever the ignored option says.
  for (const std::size_t option : {std::size_t{0}, std::size_t{4} << 20}) {
    TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                    .capacity_bytes = 1 << 20,
                                    .staging_capacity_bytes = option};
    auto runner = std::make_shared<CeilingRunner>();
    TextRunnerPool pool(runner, 1, disk, {.capacity_bytes = 4 << 20});
    assert(runner->committed == 3 << 20);
  }
  std::filesystem::remove_all(directory);
}
void DiskDirectoryHasOneOwner() {
  class CommitRunner final : public Runner {
  public:
    mutable bool committed{};
    mutable std::size_t streams{};
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->commit_backing = [this](std::size_t) { committed = true; };
      // Every execution slot takes a preservation stream when it allocates.
      resources->stream = [this, stream = std::move(resources->stream)] {
        ++streams;
        return stream();
      };
      return resources;
    }
  };
  char pattern[] = "/tmp/superroc-component-owner-test-XXXXXX";
  const std::filesystem::path directory = mkdtemp(pattern);
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .staging_capacity_bytes = 7};
  {
    TextRunnerPool owner(std::make_shared<CommitRunner>(), 1, disk);
    auto second_runner = std::make_shared<CommitRunner>();
    std::string error;
    try {
      TextRunnerPool second(second_runner, 1, disk);
    } catch (const std::exception& e) {
      error = e.what();
    }
    assert(error.find("ownership") != std::string::npos &&
           error.find(directory.string()) != std::string::npos);
    // The losing server fails before allocating slots or committing its RAM.
    assert(!second_runner->streams && !second_runner->committed);
  }
  // Ownership ends with the owning server.
  {
    auto runner = std::make_shared<CommitRunner>();
    TextRunnerPool reopened(runner, 1, disk);
    assert(runner->committed);
  }
  std::filesystem::remove_all(directory);
}
void GridDoesNotSuppressFirstDiskPrompt() {
  char pattern[] = "/tmp/superroc-component-spacing-test-XXXXXX";
  const std::filesystem::path directory = mkdtemp(pattern);
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .staging_capacity_bytes = 7};
  std::vector<TextRunnerToken> prompt(42);
  std::iota(prompt.begin(), prompt.end(), 10);
  std::uint64_t hash;
  {
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, 1 << 22, disk);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, std::span(prompt).first(40),
                            std::span(prompt).first(40));
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), 40, true,
                                     SnapshotPurpose::kHistory, {}));
    assert(lease->PublishSnapshot({prompt.begin(), prompt.begin() + 40},
                                  lease->Capture(), false));
    assert(lease->HasSnapshotFor(std::span(prompt).first(40)));
    assert(!lease->Metrics().disk_queued_bytes);
    runner->adapter->Append(state.slot, std::span(prompt).last(2),
                            std::span(prompt).last(2));
    hash = runner->adapter->RecurrentHash(state.slot);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), 42, false,
                                     SnapshotPurpose::kContinuation, {}));
    assert(lease->PublishSnapshot(prompt, lease->Capture(), false));
    assert(lease->Metrics().disk_queued_bytes > 0);
    lease->Invalidate();
  }
  {
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, 1 << 22, disk);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->restored_from_disk() && lease->cached_tokens() == 42);
    auto& state = dynamic_cast<State&>(lease->state());
    assert(runner->adapter->RecurrentHash(state.slot) == hash);
  }
  std::filesystem::remove_all(directory);
}
void PublishedResidentCheckpointKeepsDiskStep() {
  // A published checkpoint that is still resident restores from RAM, so its
  // lookup candidate carries no disk description. The next capture within
  // the step must still be refused.
  char pattern[] = "/tmp/superroc-component-step-test-XXXXXX";
  const std::filesystem::path directory = mkdtemp(pattern);
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .staging_capacity_bytes = 7,
                                        .min_checkpoint_step_tokens = 16};
  std::vector<TextRunnerToken> prompt(48);
  std::iota(prompt.begin(), prompt.end(), 10);
  const std::vector<TextRunnerToken> first(prompt.begin(), prompt.begin() + 40);
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 1, 1 << 22, disk);
  {
    auto lease = cache.Acquire(first, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, first, first);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), first.size(), false,
                                     SnapshotPurpose::kContinuation, {}));
    assert(lease->PublishSnapshot(first, lease->Capture(), false));
    assert(lease->Metrics().disk_queued_bytes > 0);
    lease->Invalidate();
    // Invalidation releases the execution slot so the idle queue can publish.
    // Wait for completion rather than guessing when a created file is attached.
    for (int i = 0; i < 500 && lease->Metrics().persistence->completed == 0;
         ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    assert(lease->Metrics().persistence->completed == 1);
  }
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(lease->cached_tokens() == first.size() &&
         !lease->restored_from_disk());
  auto& state = dynamic_cast<State&>(lease->state());
  const auto tail = std::span(prompt).subspan(first.size());
  runner->adapter->Append(state.slot, tail, tail);
  assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(), false,
                                   SnapshotPurpose::kContinuation, {}));
  assert(lease->PublishSnapshot(prompt, lease->Capture(), false));
  assert(lease->Metrics().disk_queued_bytes == 0);
  lease->Invalidate();
  std::filesystem::remove_all(directory);
}
void NearTailDiskBranchSurvivesRestart() {
  char pattern[] = "/tmp/superroc-component-branch-test-XXXXXX";
  const std::filesystem::path directory = mkdtemp(pattern);
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .staging_capacity_bytes = 7};
  std::vector<TextRunnerToken> seed(1100);
  std::iota(seed.begin(), seed.end(), 10);
  auto branch = seed;
  branch.resize(800);
  branch.back() = 9999;
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto first = pool.Acquire(seed);
    Prefill(first);
    (void)Generate(first);
    (void)first.Commit();
    auto fork = pool.Acquire(branch);
    Prefill(fork);
    (void)Generate(fork);
    (void)fork.Commit();
  }
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    branch.back() = 8888;
    auto restored = pool.Acquire(branch);
    assert(restored.cache_disk_hit());
    assert(restored.cached_prompt_tokens() == 799);
    Prefill(restored);
    const auto token = Generate(restored);
    restored.Invalidate();
    auto cold = pool.Acquire(branch, sampling::SamplingConfig{}, {}, {}, false);
    Prefill(cold);
    assert(Generate(cold) == token);
  }
  std::filesystem::remove_all(directory);
}
void UnbackedDeepRowsSurviveDiskRestart() {
  struct Gate {
    std::atomic<bool> entered{false};
    std::binary_semaphore reading{0}, release{0};
  };
  struct HeldRunner final : Runner {
    std::shared_ptr<Gate> gate = std::make_shared<Gate>();
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->copy_observed_rows =
          [gate = gate, copy = resources->copy_observed_rows](
              auto source, auto destination, cache::Stream& stream) {
            if (!gate->entered.exchange(true)) {
              gate->reading.release();
              gate->release.acquire();
            }
            return copy(source, destination, stream);
          };
      return resources;
    }
  };
  char pattern[] = "/tmp/superroc-component-deep-test-XXXXXX";
  const std::filesystem::path directory = mkdtemp(pattern);
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .staging_capacity_bytes = 8,
                                        .min_checkpoint_step_tokens = 1};
  std::vector<TextRunnerToken> prompt(5001);
  std::iota(prompt.begin(), prompt.end(), 10);
  std::uint64_t hash;
  {
    auto runner = std::make_shared<HeldRunner>();
    ComponentTextCache cache(runner, 1, 1 << 24, disk);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, prompt, prompt);
    hash = runner->adapter->RecurrentHash(state.slot);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     prompt));
    // Over 40,000 logical row bytes exceed the 32,768-byte row pool.
    auto snapshot = lease->Capture();
    assert(snapshot);
    assert(lease->PublishSnapshot(prompt, std::move(snapshot), false) == 0);
    assert(lease->Metrics().disk_queued_bytes > 40000);
    assert(runner->gate->reading.try_acquire_for(std::chrono::seconds(5)));
    const auto pending = cache.PendingPublication(prompt, {});
    assert(pending && pending->checkpoint_id &&
           pending->pending_tokens == prompt.size() &&
           pending->available_tokens == 0 && pending->Gain() == prompt.size());
    assert(!cache.PendingPublication(prompt, {}, pending->checkpoint_id + 1));
    assert(!cache.PendingPublication(std::span(prompt).first(4096), {}));
    auto different = prompt;
    ++different.front();
    assert(!cache.PendingPublication(different, {}));
    TextPromptContext image;
    image.cache_identity = {99};
    assert(!cache.PendingPublication(prompt, &image));
    (void)lease->Commit(prompt, {}, prompt);
    // A newly usable live frontier makes the pending write unhelpful. The
    // tracked job remains identifiable so its existing deadline can shrink;
    // a fresh admission must not begin waiting for it.
    const auto tracked =
        cache.PendingPublication(prompt, {}, pending->checkpoint_id);
    assert(tracked && tracked->Gain() == 0);
    assert(!cache.PendingPublication(prompt, {}));
    runner->gate->release.release();
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (cache.PendingPublication(prompt, {}, pending->checkpoint_id) &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    assert(!cache.PendingPublication(prompt, {}, pending->checkpoint_id));
  }
  {
    const auto seed_size = prompt.size();
    std::vector<TextRunnerToken> appended(63);
    std::iota(appended.begin(), appended.end(), 8000);
    prompt.insert(prompt.end(), appended.begin(), appended.end());
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, 1 << 24, disk);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->restored_from_disk() && lease->cached_tokens() == seed_size);
    auto& state = dynamic_cast<State&>(lease->state());
    assert(runner->adapter->RecurrentHash(state.slot) == hash);
    runner->adapter->Append(state.slot, appended, appended);
    hash = runner->adapter->RecurrentHash(state.slot);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     prompt));
    auto snapshot = lease->Capture();
    assert(snapshot);
    assert(lease->PublishSnapshot(prompt, std::move(snapshot), false) == 0);
    assert(lease->Metrics().disk_queued_bytes > 40000);
    (void)lease->Commit(prompt, {}, prompt);
  }
  {
    cache::ResourceLedger ledger({1 << 24, 1 << 24, 0, 0});
    cache::DiskStore store(ledger, directory, disk.capacity_bytes);
    assert(store.Entries().size() == 2);
    const cache::DiskManifest* parent = nullptr;
    const cache::DiskManifest* child = nullptr;
    for (const auto& entry : store.Entries()) {
      if (entry.Manifest().tokens.size() == 5001)
        parent = &entry.Manifest();
      else if (entry.Manifest().tokens.size() == prompt.size())
        child = &entry.Manifest();
    }
    assert(parent && child);
    for (std::size_t i = 0; i < parent->components.size(); ++i) {
      const auto& before = parent->components[i];
      const auto& after = child->components[i];
      for (std::size_t j = 0; j < before.chunks.size(); ++j)
        assert(before.chunks[j].file == after.chunks[j].file);
      if (before.private_state)
        assert(before.private_state->file != after.private_state->file);
      if (before.tail) {
        assert(after.chunks.size() > before.chunks.size());
        assert(before.tail->file != after.chunks[before.chunks.size()].file);
      }
    }
  }
  {
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, 1 << 24, disk);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->restored_from_disk() &&
           lease->cached_tokens() == prompt.size());
    auto& state = dynamic_cast<State&>(lease->state());
    assert(runner->adapter->RecurrentHash(state.slot) == hash);
  }
  std::filesystem::remove_all(directory);
}
std::uintmax_t ChunkBytes(const std::filesystem::path& directory) {
  std::uintmax_t bytes{};
  for (const auto& file :
       std::filesystem::directory_iterator(directory / "v2" / "chunks"))
    bytes += file.file_size();
  return bytes;
}
// Report every count that differs, then fail in main: one run shows the excess
// of each save path.
int count_failures = 0;
void ExpectCount(const char* what, std::uintmax_t actual,
                 std::uintmax_t expected) {
  if (actual == expected)
    return;
  std::fprintf(stderr, "%s: %ju, expected %ju\n", what, actual, expected);
  ++count_failures;
}
// Two append components of four-byte rows.
constexpr std::uintmax_t kTokenRowBytes = 8;
struct SavedTurn {
  std::uint64_t hash{};
  std::size_t cached{}, pinned{};
  bool disk{}, resident{};
};
// One turn: reuse what the cache holds, run the rest of the prompt, save, and
// wait until the background write ends. The slot stays live on request.
SavedTurn SaveTurn(Runner& runner, ComponentTextCache& cache,
                   const std::vector<TextRunnerToken>& prompt,
                   bool keep_live = false) {
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(lease->state());
  SavedTurn turn;
  turn.cached = lease->cached_tokens();
  turn.disk = lease->restored_from_disk();
  const auto rest = std::span(prompt).subspan(turn.cached);
  runner.adapter->Append(state.slot, rest, rest);
  turn.hash = runner.adapter->RecurrentHash(state.slot);
  assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(), false,
                                   SnapshotPurpose::kContinuation, {}));
  const auto before = lease->Metrics().persistence->completed;
  turn.resident = lease->PublishSnapshot(prompt, lease->Capture(), false) != 0;
  assert(lease->Metrics().disk_queued_bytes > 0);
  // The queue yields while this lease is busy, so the job still holds its
  // sources here.
  turn.pinned = lease->Metrics().persistence->pinned_bytes;
  if (keep_live)
    (void)lease->Commit(prompt, {}, prompt);
  else
    lease->Invalidate();
  for (int i = 0; i < 3000 && lease->Metrics().persistence->completed == before;
       ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  assert(lease->Metrics().persistence->completed == before + 1);
  return turn;
}
std::vector<TextRunnerToken> Conversation(std::size_t tokens,
                                          TextRunnerToken first = 10) {
  std::vector<TextRunnerToken> prompt(tokens);
  std::iota(prompt.begin(), prompt.end(), first);
  return prompt;
}
// The directory holds this many whole checkpoints, the newest of which
// continues with the same state.
void ExpectRestores(const std::filesystem::path& directory,
                    std::uint64_t capacity, std::size_t entries,
                    const std::vector<TextRunnerToken>& prompt,
                    std::uint64_t hash) {
  {
    // Every manifest finds all of its chunks, before the server cleans up.
    cache::ResourceLedger ledger({1 << 26, 1 << 26, 0, 0});
    const cache::DiskStore store(ledger, directory, capacity);
    assert(store.Stats().rejected_manifests == 0);
    assert(store.Entries().size() == entries);
  }
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(
      runner, 1, 1 << 24,
      TextRunnerDiskCacheOptions{.directory = directory.string(),
                                 .capacity_bytes = capacity});
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(lease->restored_from_disk() &&
         lease->cached_tokens() == prompt.size());
  auto& state = dynamic_cast<State&>(lease->state());
  assert(runner->adapter->RecurrentHash(state.slot) == hash);
}
void RestoredConversationWritesOnlyItsGrowth() {
  // A conversation restored from disk and saved again adds the rows of the
  // new turn. The rows it was restored from are on disk already.
  char pattern[] = "/tmp/superroc-component-growth-test-XXXXXX";
  const std::filesystem::path directory = mkdtemp(pattern);
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 22,
                                        .min_checkpoint_step_tokens = 1};
  constexpr std::size_t kSeed = 256, kStep = 16;
  std::size_t length = kSeed;
  std::uint64_t hash{};
  {
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, 1 << 24, disk);
    hash = SaveTurn(*runner, cache, Conversation(length)).hash;
  }
  auto stored = ChunkBytes(directory);
  ExpectCount("bytes of the first save", stored, kSeed * kTokenRowBytes);
  for (const char* what : {"bytes of the save after a restart",
                           "bytes of the save after two restarts"}) {
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, 1 << 24, disk);
    const auto turn = SaveTurn(*runner, cache, Conversation(length += kStep));
    assert(turn.disk && turn.resident && turn.cached == length - kStep);
    hash = turn.hash;
    const auto now = ChunkBytes(directory);
    ExpectCount(what, now - stored, kStep * kTokenRowBytes);
    stored = now;
    if (length != kSeed + 2 * kStep)
      continue;
    // The same execution continues from RAM, then from its live slot.
    const auto resident = SaveTurn(
        *runner, cache, Conversation(length += kStep), /*keep_live=*/true);
    assert(!resident.disk && resident.cached == length - kStep);
    ExpectCount("bytes of the save after a RAM restore",
                ChunkBytes(directory) - stored, kStep * kTokenRowBytes);
    stored = ChunkBytes(directory);
    const auto live = SaveTurn(*runner, cache, Conversation(length += kStep));
    assert(!live.disk && live.cached == length - kStep);
    ExpectCount("bytes of the save of a live conversation",
                ChunkBytes(directory) - stored, kStep * kTokenRowBytes);
    hash = live.hash;
  }
  ExpectRestores(directory, disk.capacity_bytes, 5, Conversation(length), hash);
  std::filesystem::remove_all(directory);
}
void DirectCaptureExtendsAPublishedCheckpoint() {
  // The first save fits in RAM. The next one does not and goes straight to
  // disk: it adds only its new rows to those the first save published.
  for (const bool keep_live : {true, false}) {
    char pattern[] = "/tmp/superroc-component-direct-test-XXXXXX";
    const std::filesystem::path directory = mkdtemp(pattern);
    const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                          .capacity_bytes = 1 << 22,
                                          .min_checkpoint_step_tokens = 1};
    constexpr std::size_t kSeed = 240, kStep = 48;
    std::uint64_t hash{};
    {
      auto runner = std::make_shared<Runner>();
      // The first save takes 120 blocks, the second needs 24 more.
      runner->row_blocks = 128;
      ComponentTextCache cache(runner, 1, 1 << 24, disk);
      assert(SaveTurn(*runner, cache, Conversation(kSeed), keep_live).resident);
      const auto stored = ChunkBytes(directory);
      ExpectCount("bytes of the save in RAM", stored, kSeed * kTokenRowBytes);
      // A direct save reads its new rows from the slot, which stays live.
      const auto direct = SaveTurn(*runner, cache, Conversation(kSeed + kStep),
                                   /*keep_live=*/true);
      assert(!direct.resident && !direct.disk && direct.cached == kSeed);
      ExpectCount(keep_live ? "bytes of the direct save of a live conversation"
                            : "bytes of the direct save after a RAM restore",
                  ChunkBytes(directory) - stored, kStep * kTokenRowBytes);
      hash = direct.hash;
    }
    ExpectRestores(directory, disk.capacity_bytes, 2,
                   Conversation(kSeed + kStep), hash);
    std::filesystem::remove_all(directory);
  }
}
void QueuedSaveHoldsOnlyUnpublishedRows() {
  // Rows that a published checkpoint holds need no copy in RAM while the job
  // waits for the worker.
  char pattern[] = "/tmp/superroc-component-pins-test-XXXXXX";
  const std::filesystem::path directory = mkdtemp(pattern);
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 22,
                                        .min_checkpoint_step_tokens = 1};
  constexpr std::size_t kSeed = 256, kStep = 16, kPrivateBlock = 64;
  std::uint64_t hash{};
  {
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, 1 << 24, disk);
    ExpectCount("bytes in the sources of the first save",
                SaveTurn(*runner, cache, Conversation(kSeed)).pinned,
                kSeed * kTokenRowBytes + kPrivateBlock);
    const auto turn = SaveTurn(*runner, cache, Conversation(kSeed + kStep));
    ExpectCount("bytes in the sources of the second save", turn.pinned,
                kStep * kTokenRowBytes + kPrivateBlock);
    hash = turn.hash;
  }
  ExpectRestores(directory, disk.capacity_bytes, 2, Conversation(kSeed + kStep),
                 hash);
  std::filesystem::remove_all(directory);
}
void EvictionBetweenQueueAndPublishKeepsChunksWhole() {
  char pattern[] = "/tmp/superroc-component-evict-test-XXXXXX";
  const std::filesystem::path directory = mkdtemp(pattern);
  TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                  .capacity_bytes = 1 << 22,
                                  .min_checkpoint_step_tokens = 1};
  constexpr std::size_t kSeed = 256, kStep = 16;
  {
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, 1 << 24, disk);
    (void)SaveTurn(*runner, cache, Conversation(kSeed));
  }
  // No room for both checkpoints: the queued job evicts the one it extends,
  // whose chunk files leave with it, and still publishes a whole one.
  disk.capacity_bytes = ManagedBytes(directory) + 1024;
  std::uint64_t hash{};
  {
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, 1 << 24, disk);
    const auto turn = SaveTurn(*runner, cache, Conversation(kSeed + kStep));
    assert(turn.disk && turn.cached == kSeed);
    hash = turn.hash;
  }
  ExpectCount("bytes of the only checkpoint left", ChunkBytes(directory),
              (kSeed + kStep) * kTokenRowBytes);
  ExpectRestores(directory, disk.capacity_bytes, 1, Conversation(kSeed + kStep),
                 hash);
  // Room for the extended conversation, not for another one as well. The
  // other one is written first and looks for a checkpoint to evict while the
  // extension waits in the queue. A write that finds no room evicts at once,
  // so a short save in front of both holds the writer until the extension is
  // queued, however slow the disk is.
  disk.capacity_bytes = ManagedBytes(directory) * 5 / 2;
  const auto extended = Conversation(kSeed + 2 * kStep);
  const auto other = Conversation(2 * kSeed, 100000);
  const auto brief = Conversation(kStep, 200000);
  {
    auto runner = std::make_shared<Runner>();
    std::promise<void> queued;
    runner->background_stream = [gate = queued.get_future().share()] {
      gate.wait();
    };
    ComponentTextCache cache(runner, 3, 1 << 24, disk);
    struct Save {
      const std::vector<TextRunnerToken>* prompt;
      std::unique_ptr<ComponentTextCache::Lease> lease;
      std::unique_ptr<TextRunnerSnapshot> snapshot;
    };
    std::vector<Save> saves;
    // The held writer keeps the lock that a restore needs: read the stored
    // conversation back before anything is queued.
    for (const auto* prompt : {&brief, &other, &extended}) {
      auto lease = cache.Acquire(*prompt, {}, {}, true, 0, true);
      auto& state = dynamic_cast<State&>(lease->state());
      const auto rest = std::span(*prompt).subspan(lease->cached_tokens());
      runner->adapter->Append(state.slot, rest, rest);
      hash = runner->adapter->RecurrentHash(state.slot);
      assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt->size(),
                                       false, SnapshotPurpose::kContinuation,
                                       {}));
      auto snapshot = lease->Capture();
      saves.push_back({prompt, std::move(lease), std::move(snapshot)});
    }
    const auto& last = *saves.back().lease;
    assert(last.restored_from_disk());
    for (auto& save : saves) {
      assert(save.lease->PublishSnapshot(*save.prompt, std::move(save.snapshot),
                                         false));
      assert(save.lease->Metrics().disk_queued_bytes > 0);
    }
    assert(last.Metrics().persistence->pending == saves.size());
    queued.set_value();
    for (const auto& save : saves)
      save.lease->Invalidate();
    const auto settled = [&] {
      const auto stats = *last.Metrics().persistence;
      return stats.completed + stats.failed;
    };
    for (int i = 0; i < 3000 && settled() < saves.size(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    // The other one evicted the short save, found the stored conversation
    // held by the waiting extension, and gave up.
    ExpectCount("saves written beside the waiting extension",
                last.Metrics().persistence->completed, 2);
    ExpectCount("saves refused beside the waiting extension",
                last.Metrics().persistence->failed, 1);
  }
  ExpectRestores(directory, disk.capacity_bytes, 2, extended, hash);
  std::filesystem::remove_all(directory);
}
void HopelessCaptureKeepsSavedPrompts() {
  // 128 row blocks: a queued disk job holds 64, two saved prompts 16 each.
  // A capture of 96 more cannot fit even without those two prompts, so they
  // stay in RAM and the capture goes to disk.
  char pattern[] = "/tmp/superroc-component-hopeless-test-XXXXXX";
  const std::filesystem::path directory = mkdtemp(pattern);
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 22,
                                        .min_checkpoint_step_tokens = 1};
  {
    auto runner = std::make_shared<Runner>();
    runner->row_blocks = 128;
    runner->private_blocks = 8;
    ComponentTextCache cache(runner, 2, 1 << 24, disk);
    const auto first = Conversation(32, 1000), second = Conversation(32, 2000);
    assert(SaveTurn(*runner, cache, first).resident);
    assert(SaveTurn(*runner, cache, second).resident);
    std::vector<std::unique_ptr<ComponentTextCache::Lease>> leases;
    for (const auto& prompt :
         {Conversation(128, 3000), Conversation(192, 4000)}) {
      auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
      auto& state = dynamic_cast<State&>(lease->state());
      runner->adapter->Append(state.slot, prompt, prompt);
      assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                       false, SnapshotPurpose::kContinuation,
                                       {}));
      const auto resident =
          lease->PublishSnapshot(prompt, lease->Capture(), false);
      assert((resident != 0) == leases.empty());
      assert(lease->Metrics().disk_queued_bytes > 0);
      leases.push_back(std::move(lease));
    }
    for (const auto& lease : leases)
      lease->Invalidate();
    for (const auto& prompt : {first, second}) {
      auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
      assert(lease->cached_tokens() == prompt.size());
      ExpectCount(
          "bytes read from disk for a saved prompt",
          lease->restored_from_disk() ? lease->restored_snapshot_bytes() : 0,
          0);
    }
  }
  std::filesystem::remove_all(directory);
}
void ManyStoredConversationsKeepSaving() {
  // The disk budget holds every conversation, but what the server knows about
  // each one takes RAM. When that runs out, the oldest ones leave: new ones
  // are still saved, and a restart opens the directory.
  char pattern[] = "/tmp/superroc-component-metadata-test-XXXXXX";
  const std::filesystem::path directory = mkdtemp(pattern);
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 1};
  constexpr std::size_t kRam = 1 << 18, kConversations = 60, kTokens = 32;
  std::size_t saved = 0;
  {
    auto runner = std::make_shared<Runner>();
    runner->row_blocks = 64;
    runner->private_blocks = 16;
    ComponentTextCache cache(runner, 1, kRam, disk);
    for (std::size_t i = 1; i <= kConversations; ++i) {
      const auto prompt = Conversation(kTokens, 1000 * i);
      auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
      auto& state = dynamic_cast<State&>(lease->state());
      runner->adapter->Append(state.slot, prompt, prompt);
      assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                       false, SnapshotPurpose::kContinuation,
                                       {}));
      assert(lease->PublishSnapshot(prompt, lease->Capture(), false));
      lease->Invalidate();
      auto stats = *lease->Metrics().persistence;
      for (int wait = 0; wait < 3000 && stats.pending; ++wait) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        stats = *lease->Metrics().persistence;
      }
      saved = stats.completed;
    }
  }
  ExpectCount("conversations saved", saved, kConversations);
  {
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, kRam, disk);
    const auto prompt = Conversation(kTokens, 1000 * kConversations);
    const auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    ExpectCount("tokens of the newest one after a restart",
                lease->cached_tokens(), kTokens);
  }
  std::filesystem::remove_all(directory);
}
void SaveThatCannotFitKeepsTheStoredOnes() {
  // What the server knows about one long conversation takes more RAM than all
  // stored ones together give back. Its save fails, and they stay.
  char pattern[] = "/tmp/superroc-component-hopeless-test-XXXXXX";
  const std::filesystem::path directory = mkdtemp(pattern);
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 1};
  constexpr std::size_t kRam = 1 << 18, kConversations = 4, kTokens = 32;
  constexpr std::size_t kLong = 320;
  auto runner = std::make_shared<Runner>();
  runner->row_blocks = 512;
  runner->private_blocks = 16;
  ComponentTextCache cache(runner, 1, kRam, disk);
  const auto save = [&](std::size_t tokens, std::size_t seed) {
    const auto prompt = Conversation(tokens, seed);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, prompt, prompt);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     {}));
    assert(lease->PublishSnapshot(prompt, lease->Capture(), false));
    lease->Invalidate();
    auto stats = *lease->Metrics().persistence;
    for (int wait = 0; wait < 3000 && stats.pending; ++wait) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      stats = *lease->Metrics().persistence;
    }
    return stats;
  };
  for (std::size_t i = 1; i <= kConversations; ++i)
    ExpectCount("short conversations saved", save(kTokens, 1000 * i).completed,
                i);
  const auto stored = [&] {
    return std::distance(
        std::filesystem::directory_iterator(directory / "v2" / "manifests"),
        {});
  };
  ExpectCount("files of the short ones", stored(), kConversations);
  const auto stats = save(kLong, 1000000);
  ExpectCount("saves after the long one", stats.completed, kConversations);
  ExpectCount("failed saves", stats.failed, 1);
  ExpectCount("stored conversations after it", stored(), kConversations);
  std::filesystem::remove_all(directory);
}
}  // namespace
int main() {
  PublishedResidentCheckpointKeepsDiskStep();
  CancelledPrefillKeepsCompletedSteps();
  BackingPreparationFollowsCaptures();
  PrefillLookaheadReachesTheNextFrontier();
  CompletedCancelledPromptGetsARetrySnapshot();
  BudgetUsesAllocatedSlotsInsteadOfLazyStateClaim();
  InPassCapturePreservesBoundaryAndLiveTail();
  BackgroundCopyIsPreparedByTheModelThread();
  ColdAcquireResetsOnce();
  FailedRestoreResetsOnce();
  FailedPostRestoreStepKeepsTheLeaseCold();
  RestoreFromBusyBorrowedSource();
  ImageAfterCachedTextPrefixCaptures();
  ColdAssignmentPrefersPreservedSlot();
  ColdAssignmentKeepsLiveFrontiers();
  FailedLiveFrontierIndexKeepsReplyAndSlot();
  ColdSideRequestsKeepPreservedDeepFrontier();
  ReuseAndBranches();
  EditBoundariesSurviveActualBackingPressure();
  ReusedConversationOutlivesOneUseRequests();
  RestartAndCorruption();
  FailedCaptureKeepsPublishedBoundary();
  GridReservationUsesBoundaryPrefix();
  DualInPassReservationAndPublish();
  BackingPressureKeepsSharedPrefix();
  BackingPressureKeepsSharedPrefix(true);
  FragmentedBackingKeepsCompletePrompt();
  DiskBudgetEvictsAnUnpinnedConversation();
  LoweredDiskBudgetEvictsOldestAtStartup();
  OrphansLeaveBeforeCheckpoints();
  StagingIsInternal();
  StagingCountsAgainstRamCeiling();
  DiskDirectoryHasOneOwner();
  GridDoesNotSuppressFirstDiskPrompt();
  NearTailDiskBranchSurvivesRestart();
  UnbackedDeepRowsSurviveDiskRestart();
  RestoredConversationWritesOnlyItsGrowth();
  DirectCaptureExtendsAPublishedCheckpoint();
  QueuedSaveHoldsOnlyUnpublishedRows();
  EvictionBetweenQueueAndPublishKeepsChunksWhole();
  HopelessCaptureKeepsSavedPrompts();
  ManyStoredConversationsKeepSaving();
  SaveThatCannotFitKeepsTheStoredOnes();
  return count_failures != 0;
}
