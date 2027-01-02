#include "src/cli/serve/continuation_cache.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/snapshot_budget.hpp"

namespace {

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}

struct FakeState final : superroc::server::ContinuationState {
  FakeState(std::size_t state_id, std::vector<std::size_t>* invalidations)
      : id(state_id), invalidation_counts(invalidations) {}

  void Invalidate() noexcept override { ++invalidation_counts->at(id); }

  std::size_t id;
  std::size_t value{0};
  std::vector<std::size_t>* invalidation_counts;
};

struct FakeSnapshot final : superroc::server::ContinuationSnapshot {
  explicit FakeSnapshot(
      std::size_t value, std::size_t payload_bytes = sizeof(std::size_t),
      const superroc::server::ContinuationState* owner = nullptr)
      : value(value), payload_bytes(payload_bytes), owner(owner) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return payload_bytes;
  }
  void AppendSharedPieces(std::vector<SharedPiece>& pieces) const override {
    for (const auto& piece : shared)
      pieces.push_back(piece);
  }
  [[nodiscard]] bool PrefersState(const superroc::server::ContinuationState&
                                      state) const noexcept override {
    return owner == &state &&
           (!bound || static_cast<const FakeState&>(state).value == value);
  }
  [[nodiscard]] bool BoundToState() const noexcept override { return bound; }

  std::size_t value;
  std::size_t payload_bytes;
  const superroc::server::ContinuationState* owner;
  bool bound{false};
  std::vector<SharedPiece> shared;
};

void TestBoundSnapshot(bool shorter) {
  using namespace superroc::server;
  using Tokens = std::vector<ContinuationToken>;
  constexpr auto bytes = sizeof(std::size_t);
  std::vector<std::size_t> invalidations(2);
  std::size_t next_id = 0;
  ContinuationCache cache(
      2, [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
      {.restore =
           [](ContinuationState& state, const ContinuationSnapshot& snapshot) {
             Expect(!snapshot.BoundToState() || snapshot.PrefersState(state),
                    "bound restore must use the state with the rows");
             dynamic_cast<FakeState&>(state).value =
                 dynamic_cast<const FakeSnapshot&>(snapshot).value;
           },
       .capacity_bytes = [] { return 2 * sizeof(std::size_t); },
       .on_event = {}});
  auto root = cache.Acquire(Tokens{1, 2, 3});
  auto& owner = dynamic_cast<FakeState&>(root.state());
  if (shorter) {
    Expect(root.TryReserveSnapshot(bytes, 2), "reserve portable prefix");
    Expect(root.PublishSnapshot({1, 2}, std::make_unique<FakeSnapshot>(2)) ==
               bytes,
           "publish portable prefix");
  }
  owner.value = 3;
  auto bound = std::make_shared<FakeSnapshot>(owner.value, bytes, &owner);
  bound->bound = true;
  Expect(root.TryReserveSnapshot(bytes, 3, false,
                                 SnapshotPurpose::kContinuation, {}, true),
         "reserve bound prefix");
  Expect(root.Commit({1, 2, 3}, std::move(bound), {1, 2, 3, 4, 5}) == bytes,
         "publish bound prefix");
  const Tokens next{1, 2, 3, 6};
  auto hit = cache.Acquire(next);
  Expect(hit.cached_tokens() == 3 && &hit.state() == &owner,
         "bound restore overrides the live frontier and the idle peer");
  auto peer = cache.Acquire(next);
  Expect(&peer.state() != &owner && peer.cached_tokens() == (shorter ? 2U : 0U),
         "a busy owner cannot lend rows to a peer");
  Expect(cache.retained_snapshot_bytes() == (shorter ? 2 : 1) * bytes,
         "a busy owner keeps its bound snapshot");
  peer.Invalidate();
  owner.value = 0;
  hit.Invalidate();
  Expect(cache.CachedPrefixTokens(next) == (shorter ? 2U : 0U),
         "overwritten rows cannot be advertised");
  auto after = cache.Acquire(next);
  Expect(after.cached_tokens() == (shorter ? 2U : 0U) &&
             after.cache_hit() == shorter,
         "overwritten rows leave only a portable prefix");
  Expect(cache.retained_snapshot_bytes() == (shorter ? bytes : 0),
         "lost rows release the bound payload");
}

void TestBoundSnapshotPressure() {
  using namespace superroc::server;
  using Tokens = std::vector<ContinuationToken>;
  constexpr auto bytes = sizeof(std::size_t);
  std::vector<std::size_t> invalidations(1);
  const auto factory = [&] {
    return std::make_unique<FakeState>(0, &invalidations);
  };
  const auto support = [](std::size_t capacity) {
    return ContinuationCache::SnapshotSupport{
        .restore =
            [](ContinuationState& state, const ContinuationSnapshot& snapshot) {
              Expect(!snapshot.BoundToState() || snapshot.PrefersState(state),
                     "only the owner can restore bound rows");
            },
        .capacity_bytes = [capacity] { return capacity; },
        .on_event = {}};
  };
  const auto reserve = [](ContinuationCache::Lease& lease, const Tokens& key) {
    return lease.TryReserveSnapshot(bytes, key.size(), false,
                                    SnapshotPurpose::kContinuation, key, true);
  };
  const auto light = [](ContinuationCache::Lease& lease) {
    auto& owner = dynamic_cast<FakeState&>(lease.state());
    auto copy = std::make_shared<FakeSnapshot>(owner.value, sizeof(owner.value),
                                               &owner);
    copy->bound = true;
    return copy;
  };
  const Tokens a{1}, b{2};
  for (const bool byte_limit : {true, false}) {
    ContinuationCache cache(1, factory, support(byte_limit ? bytes : 2 * bytes),
                            byte_limit ? 2 : 1);
    auto first = cache.Acquire(a);
    Expect(first.TryReserveSnapshot(bytes, a.size()) &&
               first.Commit(a, std::make_shared<FakeSnapshot>(1)) == bytes,
           "retain a portable copy of the first conversation");
    auto second = cache.Acquire(b);
    if (byte_limit) {
      Expect(!reserve(second, b), "bound bytes cannot evict a portable copy");
      second.Invalidate();
    } else {
      Expect(reserve(second, b), "there are free bytes but no free records");
      Expect(second.Commit(b, light(second)) == 0,
             "a bound copy cannot take a portable record");
    }
    Expect(cache.retained_snapshot_bytes() == bytes &&
               cache.reserved_snapshot_bytes() == 0 &&
               cache.CachedPrefixTokens(b) == 0 &&
               cache.Acquire(a).cached_tokens() == a.size(),
           "the portable copy survives and no reservation remains");
  }

  const Tokens prompt{1, 2, 3, 4, 5};
  const Tokens short_prefix{1, 2}, long_prefix{1, 2, 3, 4}, other{9, 8};
  const auto retain = [&](ContinuationCache& cache, const Tokens& key,
                          SnapshotPurpose purpose =
                              SnapshotPurpose::kContinuation) {
    auto lease = cache.Acquire(key);
    Expect(lease.TryReserveSnapshot(bytes, key.size(), false, purpose, key) &&
               lease.Commit(key, std::make_shared<FakeSnapshot>(key.size())) ==
                   bytes,
           "retain a portable prefix");
  };
  for (const bool byte_limit : {true, false}) {
    ContinuationCache cache(1, factory, support(byte_limit ? bytes : 2 * bytes),
                            byte_limit ? 2 : 1);
    retain(cache, short_prefix);
    auto lease = cache.Acquire(prompt);
    Expect(
        reserve(lease, prompt) && lease.Commit(prompt, light(lease)) == bytes,
        "a light copy may replace its own 40 percent prefix");
    Expect(cache.CachedPrefixTokens(short_prefix) == 0 &&
               cache.CachedPrefixTokens(prompt) == prompt.size() &&
               cache.retained_snapshot_bytes() == bytes &&
               cache.reserved_snapshot_bytes() == 0,
           "only the light copy remains under byte or record pressure");
  }
  const auto protected_copy = [&](const Tokens& key, SnapshotPurpose purpose) {
    ContinuationCache cache(1, factory, support(bytes), 2);
    retain(cache, key, purpose);
    auto lease = cache.Acquire(prompt);
    Expect(!reserve(lease, prompt), "a protected copy prevents admission");
    lease.Invalidate();
    Expect(cache.CachedPrefixTokens(key) == key.size() &&
               cache.retained_snapshot_bytes() == bytes &&
               cache.reserved_snapshot_bytes() == 0,
           "refusal keeps the protected prefix and releases the reservation");
  };
  protected_copy(long_prefix, SnapshotPurpose::kContinuation);
  protected_copy(other, SnapshotPurpose::kContinuation);
  protected_copy(short_prefix, SnapshotPurpose::kBranchPoint);
  {
    ContinuationCache cache(1, factory, support(2 * bytes), 3);
    retain(cache, short_prefix);
    retain(cache, other);
    auto lease = cache.Acquire(prompt);
    Expect(
        !lease.TryReserveSnapshot(2 * bytes, prompt.size(), false,
                                  SnapshotPurpose::kContinuation, prompt, true),
        "the removable prefix alone cannot make enough room");
    lease.Invalidate();
    Expect(cache.CachedPrefixTokens(short_prefix) == short_prefix.size() &&
               cache.CachedPrefixTokens(other) == other.size() &&
               cache.retained_snapshot_bytes() == 2 * bytes &&
               cache.reserved_snapshot_bytes() == 0,
           "an impossible reservation leaves both copies intact");
  }

  ContinuationCache cache(1, factory, support(2 * bytes), 3);
  Tokens prefix;
  for (const auto token : Tokens{1, 2, 3}) {
    prefix.push_back(token);
    auto lease = cache.Acquire(prefix);
    Expect(
        reserve(lease, prefix) && lease.Commit(prefix, light(lease)) == bytes,
        "a bound copy may displace an older bound copy");
  }
  Expect(cache.CachedPrefixTokens(a) == 0 &&
             cache.CachedPrefixTokens(Tokens{1, 2}) == 2 &&
             cache.CachedPrefixTokens(prefix) == prefix.size() &&
             cache.retained_snapshot_bytes() == 2 * bytes &&
             cache.reserved_snapshot_bytes() == 0,
         "only the oldest bound copy leaves the cache");
}

void TestBorrowedSnapshotPrefersAvailableOwner() {
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  std::vector<std::size_t> invalidations(2);
  std::size_t next_id = 0;
  superroc::server::ContinuationCache cache(
      2, [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
      {.restore =
           [](superroc::server::ContinuationState& state,
              const superroc::server::ContinuationSnapshot& snapshot) {
             dynamic_cast<FakeState&>(state).value =
                 dynamic_cast<const FakeSnapshot&>(snapshot).value;
           },
       .capacity_bytes = [] { return 1024; },
       .on_event = {}});
  auto root = cache.Acquire(Tokens{1, 2, 3});
  auto* owner = &root.state();
  Expect(root.TryReserveSnapshot(sizeof(std::size_t), 3), "reserve root");
  root.Commit({1, 2, 3},
              std::make_unique<FakeSnapshot>(7, sizeof(std::size_t), owner));
  auto first = cache.Acquire(Tokens{1, 2, 3, 4});
  Expect(first.cache_hit() && &first.state() == owner &&
             dynamic_cast<FakeState&>(first.state()).value == 7,
         "restore prefers the owner over an older unused state");
  auto second = cache.Acquire(Tokens{1, 2, 3, 5});
  Expect(second.cache_hit() && &second.state() != owner &&
             dynamic_cast<FakeState&>(second.state()).value == 7,
         "a busy owner does not block a branch into another state");
  first.Invalidate();
  second.Invalidate();
}

void TestBorrowedSnapshotKeepsOwnersLiveFrontier() {
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  std::vector<std::size_t> invalidations(2);
  std::size_t next_id = 0;
  superroc::server::ContinuationCache cache(
      2, [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
      {.restore =
           [](superroc::server::ContinuationState& state,
              const superroc::server::ContinuationSnapshot& snapshot) {
             dynamic_cast<FakeState&>(state).value =
                 dynamic_cast<const FakeSnapshot&>(snapshot).value;
           },
       .capacity_bytes = [] { return 1024; },
       .on_event = {}});
  // A conversation leaves its prompt checkpoint and, in the state that owns
  // the checkpoint's rows, its live frontier: prompt plus reply.
  auto conversation = cache.Acquire(Tokens{1, 2, 3});
  auto* owner = &conversation.state();
  dynamic_cast<FakeState&>(*owner).value = 9;
  Expect(conversation.TryReserveSnapshot(sizeof(std::size_t), 3),
         "reserve the prompt checkpoint");
  conversation.Commit(
      {1, 2, 3}, std::make_unique<FakeSnapshot>(7, sizeof(std::size_t), owner),
      {1, 2, 3, 4, 5});
  // A branch from the checkpoint takes the other, free state.
  auto branch = cache.Acquire(Tokens{1, 2, 3, 6});
  Expect(branch.cache_hit() && &branch.state() != owner &&
             dynamic_cast<FakeState&>(branch.state()).value == 7,
         "a branch restores into a free state, not the owner's live frontier");
  branch.Invalidate();
  // The conversation's next turn still continues from its live frontier.
  auto next = cache.Acquire(Tokens{1, 2, 3, 4, 5, 8});
  Expect(next.cache_hit() && next.cached_tokens() == 5 &&
             &next.state() == owner &&
             dynamic_cast<FakeState&>(next.state()).value == 9,
         "the next turn reuses the generated reply");
  next.Invalidate();
}

void TestBorrowedSnapshotRetryReplacesOwnersReply() {
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  std::vector<std::size_t> invalidations(2);
  std::size_t next_id = 0;
  superroc::server::ContinuationCache cache(
      2, [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
      {.restore =
           [](superroc::server::ContinuationState& state,
              const superroc::server::ContinuationSnapshot& snapshot) {
             dynamic_cast<FakeState&>(state).value =
                 dynamic_cast<const FakeSnapshot&>(snapshot).value;
           },
       .capacity_bytes = [] { return 1024; },
       .on_event = {}});
  auto conversation = cache.Acquire(Tokens{1, 2, 3});
  auto* owner = &conversation.state();
  dynamic_cast<FakeState&>(*owner).value = 9;
  Expect(conversation.TryReserveSnapshot(sizeof(std::size_t), 3),
         "reserve the prompt checkpoint");
  conversation.Commit(
      {1, 2, 3}, std::make_unique<FakeSnapshot>(7, sizeof(std::size_t), owner),
      {1, 2, 3, 4, 5});
  // Retrying the prompt replaces the reply, so the owner's rows are reused
  // and the other state, which may hold another conversation, is kept.
  auto retry = cache.Acquire(Tokens{1, 2, 3});
  Expect(retry.cache_hit() && &retry.state() == owner &&
             dynamic_cast<FakeState&>(retry.state()).value == 7,
         "a retry restores into the owner whose reply it replaces");
  retry.Invalidate();
}

void TestColdMissThenExactExtensionHit() {
  std::vector<std::size_t> invalidations(1);
  std::size_t next_id = 0;
  superroc::server::ContinuationCache cache(1, [&] {
    return std::make_unique<FakeState>(next_id++, &invalidations);
  });

  const std::vector<superroc::server::ContinuationToken> first_prompt{1, 2, 3};
  {
    auto lease = cache.Acquire(first_prompt);
    Expect(static_cast<bool>(lease), "cold request acquires the slot");
    Expect(!lease.cache_hit(), "first request is a cache miss");
    Expect(lease.lookup().miss_reason == "no_checkpoint",
           "cold miss is distinguished from changed input");
    Expect(lease.cached_tokens() == 0, "cold request reuses no tokens");
    Expect(dynamic_cast<FakeState&>(lease.state()).id == 0,
           "lease exposes the opaque model state");
    lease.Commit({1, 2, 3, 4});
  }

  const std::vector<superroc::server::ContinuationToken> extension{1, 2, 3,
                                                                   4, 5, 6};
  {
    auto lease = cache.Acquire(extension);
    Expect(lease.cache_hit(), "exact extension reuses the slot");
    Expect(lease.lookup().miss_reason.empty(), "hits carry no miss reason");
    Expect(lease.cached_tokens() == 4,
           "hit reports the complete retained prefix");
    Expect(dynamic_cast<FakeState&>(lease.state()).id == 0,
           "hit returns the same opaque state");
    Expect(invalidations[0] == 0, "hit does not invalidate retained state");
    lease.Commit(extension);
  }
}

void TestDivergenceInvalidatesOldState() {
  std::vector<std::size_t> invalidations(1);
  superroc::server::ContinuationCache cache(
      1, [&] { return std::make_unique<FakeState>(0, &invalidations); });

  {
    auto lease =
        cache.Acquire(std::vector<superroc::server::ContinuationToken>{1, 2});
    lease.Commit({1, 2, 3});
  }
  {
    auto lease =
        cache.Acquire(std::vector<superroc::server::ContinuationToken>{1, 9});
    Expect(!lease.cache_hit(), "divergent request is a miss");
    Expect(lease.lookup().miss_reason == "prefix_changed" &&
               lease.lookup().common_prefix_tokens == 1 &&
               lease.lookup().checkpoint_tokens == 3,
           "miss identifies the first changed token without exposing it");
    Expect(invalidations[0] == 1,
           "divergence invalidates the previous model state");
    lease.Commit({1, 9});
  }
}

void TestUncommittedLeaseIsInvalidated() {
  std::vector<std::size_t> invalidations(1);
  superroc::server::ContinuationCache cache(
      1, [&] { return std::make_unique<FakeState>(0, &invalidations); });

  {
    auto lease =
        cache.Acquire(std::vector<superroc::server::ContinuationToken>{7});
    Expect(static_cast<bool>(lease), "request acquires the slot");
  }
  Expect(invalidations[0] == 1,
         "abandoned request invalidates partially computed state");

  auto retry =
      cache.Acquire(std::vector<superroc::server::ContinuationToken>{7, 8});
  Expect(!retry.cache_hit(), "abandoned state is never reused");
  retry.Commit({7, 8});
}

void TestLongestAvailablePrefixWins() {
  std::vector<std::size_t> invalidations(2);
  std::size_t next_id = 0;
  superroc::server::ContinuationCache cache(2, [&] {
    return std::make_unique<FakeState>(next_id++, &invalidations);
  });

  {
    auto first =
        cache.Acquire(std::vector<superroc::server::ContinuationToken>{1});
    first.Commit({1, 2});
  }
  {
    auto second =
        cache.Acquire(std::vector<superroc::server::ContinuationToken>{9});
    second.Commit({9, 8, 7});
  }

  auto lease = cache.Acquire(
      std::vector<superroc::server::ContinuationToken>{9, 8, 7, 6});
  Expect(lease.cache_hit(), "one available entry matches");
  Expect(lease.cached_tokens() == 3, "longest exact prefix is selected");
  Expect(dynamic_cast<FakeState&>(lease.state()).id == 1,
         "matching state is selected rather than an arbitrary slot");
  lease.Commit({9, 8, 7, 6});
}

void TestWaitingAcquireCanBeCancelled() {
  std::vector<std::size_t> invalidations(1);
  superroc::server::ContinuationCache cache(
      1, [&] { return std::make_unique<FakeState>(0, &invalidations); });
  auto held =
      cache.Acquire(std::vector<superroc::server::ContinuationToken>{1, 2, 3});
  std::atomic<bool> cancelled{true};

  auto cancelled_lease = cache.Acquire(
      std::vector<superroc::server::ContinuationToken>{1, 2, 3, 4},
      [&] { return cancelled.load(); });
  Expect(!cancelled_lease, "cancelled waiter does not acquire a state");
  held.Commit({1, 2, 3});
}

void TestCachedPrefixTokensPeeksWithoutLeasing() {
  std::vector<std::size_t> invalidations(1);
  std::size_t next_id = 0;
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  superroc::server::ContinuationCache cache(
      1, [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
      {
          .restore = [](superroc::server::ContinuationState&,
                        const superroc::server::ContinuationSnapshot&) {},
          .capacity_bytes = [] { return 1024; },
          .on_event = {},
      });
  Expect(cache.CachedPrefixTokens(Tokens{1, 2, 3}) == 0,
         "an empty cache has no reusable prefix");
  {
    auto root = cache.Acquire(Tokens{1, 2, 3});
    Expect(root.TryReserveSnapshot(sizeof(std::size_t), 3),
           "root snapshot reserves capacity");
    root.Commit({1, 2, 3}, std::make_unique<FakeSnapshot>(7));
  }
  Expect(cache.CachedPrefixTokens(Tokens{1, 2, 3, 4}) == 3,
         "a retained prefix of the prompt is reported");
  Expect(cache.CachedPrefixTokens(Tokens{1, 2}) == 0 &&
             cache.CachedPrefixTokens(Tokens{1, 9, 3, 4}) == 0,
         "shorter or diverging prompts do not reuse the checkpoint");
  const std::vector<std::uint8_t> image{5};
  Expect(cache.CachedPrefixTokens(Tokens{1, 2, 3, 4}, image) == 0,
         "a different input identity does not match");
  // Peeking leases nothing: the single state slot remains available.
  auto lease = cache.Acquire(Tokens{1, 2, 3, 4});
  Expect(lease.cache_hit() && lease.cached_tokens() == 3,
         "a peek does not consume the checkpoint or the state slot");
  lease.Invalidate();
}

void TestBranchPointOutlivesOlderTurnsUnderPressure() {
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  for (const bool branched : {false, true}) {
    std::vector<std::size_t> invalidations(1);
    std::size_t next_id = 0;
    // Room for four snapshots; the fifth evicts one.
    superroc::server::ContinuationCache cache(
        1,
        [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
        {
            .restore = [](superroc::server::ContinuationState&,
                          const superroc::server::ContinuationSnapshot&) {},
            .capacity_bytes = [] { return 4 * sizeof(std::size_t); },
            .on_event = {},
        },
        8);
    const auto retain = [&](const Tokens& tokens) {
      auto lease = cache.Acquire(tokens);
      Expect(lease.TryReserveSnapshot(sizeof(std::size_t), tokens.size()),
             "test snapshot is admitted");
      lease.Commit(tokens, std::make_unique<FakeSnapshot>(tokens.size()));
    };
    retain({9, 9, 9});        // An older, unrelated conversation.
    retain({1, 2, 3});        // The shared system prompt.
    retain({1, 2, 3, 4, 4});  // A conversation continuing from it.
    if (branched)
      retain({1, 2, 3, 5, 5});  // A second one diverging after it.
    else
      retain({7, 7});
    retain({8, 8, 8, 8});  // Pressure: one checkpoint must go.
    const auto prefix = cache.CachedPrefixTokens(Tokens{1, 2, 3, 6});
    const auto unrelated = cache.CachedPrefixTokens(Tokens{9, 9, 9, 1});
    Expect(branched ? prefix == 3 && unrelated == 0
                    : prefix == 0 && unrelated == 3,
           "a shared prefix outlives older checkpoints only once it branches");
  }
}

void TestLearnedBranchPointOutlivesItsOlderBranch() {
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  using superroc::server::SnapshotPurpose;
  // A chat bridge replays its last user message without the metadata it sent,
  // so each request diverges where the previous user turn starts. Its own new
  // boundary extends the learned point; neither a warm turn advancing from it
  // nor a cold turn publishing it may evict it before other families' copies.
  for (const bool warm : {true, false}) {
    std::vector<std::size_t> invalidations(1);
    superroc::server::ContinuationCache cache(
        1, [&] { return std::make_unique<FakeState>(0, &invalidations); },
        {.restore =
             [](auto& state, const auto& snapshot) {
               dynamic_cast<FakeState&>(state).value =
                   dynamic_cast<const FakeSnapshot&>(snapshot).value;
             },
         .capacity_bytes = [] { return 4 * sizeof(std::size_t); },
         .on_event = {}},
        8);
    const auto retain = [&](const Tokens& tokens, std::size_t value,
                            SnapshotPurpose purpose) {
      auto lease = cache.Acquire(tokens);
      Expect(lease.TryReserveSnapshot(sizeof(std::size_t), tokens.size(), true,
                                      purpose),
             "initial checkpoint fits without eviction");
      lease.Commit(tokens, std::make_unique<FakeSnapshot>(value));
    };
    retain({9, 9, 9}, 9003, SnapshotPurpose::kContinuation);
    retain({7, 7, 7}, 7003, SnapshotPurpose::kContinuation);
    // The previous turn's boundary ends in the live message the next request
    // rewrites; the turn before it already diverged at the learned point.
    retain({1, 2, 3}, 1003, SnapshotPurpose::kBranchPoint);
    retain({1, 2, 3, 4, 4}, 2005, SnapshotPurpose::kContinuation);

    const Tokens incoming{1, 2, 3, 5, 5};
    auto turn = cache.Acquire(incoming, {}, {}, {}, warm);
    Expect(turn.cached_tokens() == (warm ? 3 : 0),
           "a warm turn restores the learned branch point");
    Expect(turn.TryReserveSnapshot(sizeof(std::size_t), incoming.size(), !warm,
                                   SnapshotPurpose::kContinuation, incoming),
           "the new boundary evicts another checkpoint");
    turn.Commit(incoming, std::make_unique<FakeSnapshot>(3005));

    auto next = cache.Acquire(Tokens{1, 2, 3, 6, 6});
    Expect(next.cached_tokens() == 3 &&
               dynamic_cast<FakeState&>(next.state()).value == 1003,
           "the learned branch point outlives its own family's new boundary");
    next.Invalidate();
    Expect(cache.CachedPrefixTokens(Tokens{9, 9, 9, 1}) == 0 &&
               cache.CachedPrefixTokens(Tokens{7, 7, 7, 1}) == 3,
           "the oldest other family's checkpoint yields instead");
  }
}

void TestDeeperLearnedBranchPointSupersedesShallower() {
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  using superroc::server::SnapshotPurpose;
  std::vector<std::size_t> invalidations(1);
  superroc::server::ContinuationCache cache(
      1, [&] { return std::make_unique<FakeState>(0, &invalidations); },
      {.restore = [](superroc::server::ContinuationState&,
                     const superroc::server::ContinuationSnapshot&) {},
       .capacity_bytes = [] { return 4 * sizeof(std::size_t); },
       .on_event = {}},
      8);
  const auto retain = [&](const Tokens& tokens, SnapshotPurpose purpose) {
    auto lease = cache.Acquire(tokens);
    Expect(lease.TryReserveSnapshot(sizeof(std::size_t), tokens.size(), true,
                                    purpose),
           "test snapshot is admitted");
    lease.Commit(tokens, std::make_unique<FakeSnapshot>(tokens.size()));
  };
  retain({9, 9, 9}, SnapshotPurpose::kContinuation);
  retain({1, 2, 3}, SnapshotPurpose::kBranchPoint);
  retain({1, 2, 3, 4, 5}, SnapshotPurpose::kBranchPoint);
  retain({1, 2, 3, 4, 5, 6}, SnapshotPurpose::kContinuation);
  retain({8, 8, 8}, SnapshotPurpose::kContinuation);  // Pressure.
  Expect(cache.CachedPrefixTokens(Tokens{1, 2, 3, 7}) == 0 &&
             cache.CachedPrefixTokens(Tokens{1, 2, 3, 4, 5, 7}) == 5 &&
             cache.CachedPrefixTokens(Tokens{9, 9, 9, 1}) == 3,
         "only the deepest learned branch point of a family stays protected");
}

void TestRestoredSharedPrefixOutlivesFrozenFrontiers() {
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  using superroc::server::SnapshotPurpose;
  // Conversations share a system prompt whose grid checkpoint is history.
  // Once a second conversation restores it and diverges, it is a branch point:
  // freezing a continued frontier under byte pressure must evict an older
  // turn's checkpoint, not the prefix every new conversation restores.
  for (const bool restored : {false, true}) {
    std::vector<std::size_t> invalidations(2);
    std::size_t next_id = 0;
    superroc::server::ContinuationCache cache(
        2,
        [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
        {.restore = [](superroc::server::ContinuationState&,
                       const superroc::server::ContinuationSnapshot&) {},
         .capacity_bytes = [] { return 4 * sizeof(std::size_t); },
         .on_event = {}},
        8);
    const Tokens unrelated{9, 9, 9};
    auto other = cache.Acquire(unrelated);
    Expect(other.TryReserveSnapshot(sizeof(std::size_t), unrelated.size()),
           "the unrelated checkpoint fits");
    other.Commit(unrelated, std::make_unique<FakeSnapshot>(9));

    const Tokens shared{1, 2, 3};
    const Tokens first{1, 2, 3, 4, 4};
    auto a = cache.Acquire(first);
    Expect(a.TryReserveSnapshot(sizeof(std::size_t), shared.size(), true,
                                SnapshotPurpose::kHistory),
           "the shared grid checkpoint fits");
    a.PublishSnapshot(shared, std::make_unique<FakeSnapshot>(3), true);
    Expect(a.TryReserveSnapshot(sizeof(std::size_t), first.size(), false,
                                SnapshotPurpose::kContinuation, first),
           "the first prompt checkpoint fits");
    a.Commit(first, std::make_unique<FakeSnapshot>(5), {1, 2, 3, 4, 4, 8, 8});

    const Tokens second{1, 2, 3, 5, 5};
    auto b = cache.Acquire(second, {}, {}, {}, restored);
    Expect(b.cached_tokens() == (restored ? shared.size() : 0),
           "the second conversation restores the shared prefix when allowed");
    Expect(b.TryReserveSnapshot(sizeof(std::size_t), second.size(), false,
                                SnapshotPurpose::kContinuation, second),
           "the second prompt checkpoint fits");
    b.Commit(second, std::make_unique<FakeSnapshot>(6), {1, 2, 3, 5, 5, 8});

    // The first conversation continues from its live frontier and freezes it.
    const Tokens next{1, 2, 3, 4, 4, 8, 8, 6};
    auto turn = cache.Acquire(next);
    Expect(turn.cached_tokens() == 7, "the next turn continues the frontier");
    Expect(turn.TryReserveSnapshot(sizeof(std::size_t), next.size(), false,
                                   SnapshotPurpose::kContinuation, next),
           "the frozen frontier evicts one checkpoint");
    turn.Commit(next, std::make_unique<FakeSnapshot>(8));

    Expect(
        cache.CachedPrefixTokens(Tokens{1, 2, 3, 7, 7}) ==
            (restored ? shared.size() : 0),
        "a restored shared prefix outlives a frozen frontier under pressure");
    Expect(cache.CachedPrefixTokens(first) ==
               (restored ? shared.size() : first.size()),
           "the continued conversation's older checkpoint yields instead");
  }
}

void TestSnapshotCanBranchIntoTwoIndependentStateSlots() {
  std::vector<std::size_t> invalidations(2);
  std::size_t next_id = 0;
  superroc::server::ContinuationCache cache(
      2, [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
      {
          .restore =
              [](superroc::server::ContinuationState& state,
                 const superroc::server::ContinuationSnapshot& snapshot) {
                auto& fake = dynamic_cast<FakeState&>(state);
                const auto& saved = dynamic_cast<const FakeSnapshot&>(snapshot);
                fake.value = saved.value;
              },
          .capacity_bytes = [] { return 1024; },
          .on_event = {},
      });

  {
    auto root = cache.Acquire(
        std::vector<superroc::server::ContinuationToken>{1, 2, 3});
    dynamic_cast<FakeState&>(root.state()).value = 7;
    Expect(root.TryReserveSnapshot(sizeof(std::size_t), 3),
           "root snapshot reserves aggregate capacity before allocation");
    root.Commit({1, 2, 3}, std::make_unique<FakeSnapshot>(7));
  }

  auto first = cache.Acquire(
      std::vector<superroc::server::ContinuationToken>{1, 2, 3, 4});
  auto second = cache.Acquire(
      std::vector<superroc::server::ContinuationToken>{1, 2, 3, 5});
  Expect(first.cache_hit() && second.cache_hit(),
         "one snapshot can satisfy two simultaneous leases");
  auto& first_state = dynamic_cast<FakeState&>(first.state());
  auto& second_state = dynamic_cast<FakeState&>(second.state());
  Expect(first_state.id != second_state.id,
         "snapshot branches use different mutable state slots");
  Expect(first_state.value == 7 && second_state.value == 7,
         "both mutable states restore the root payload");

  first_state.value = 8;
  second_state.value = 9;
  Expect(first.TryReserveSnapshot(sizeof(std::size_t), 4),
         "first branch reserves snapshot capacity");
  Expect(second.TryReserveSnapshot(sizeof(std::size_t), 4),
         "second branch reserves snapshot capacity");
  first.Commit({1, 2, 3, 4}, std::make_unique<FakeSnapshot>(8));
  second.Commit({1, 2, 3, 5}, std::make_unique<FakeSnapshot>(9));

  auto root_again = cache.Acquire(
      std::vector<superroc::server::ContinuationToken>{1, 2, 3, 6});
  Expect(root_again.cache_hit() && root_again.cached_tokens() == 3,
         "branch commits preserve the shared root snapshot");
  Expect(dynamic_cast<FakeState&>(root_again.state()).value == 7,
         "branch mutation never changes the immutable root payload");
  root_again.Invalidate();
}

void TestByteCapacityEvictsBeforeSnapshotAllocation() {
  using superroc::server::SnapshotEventAction;
  using superroc::server::SnapshotEventReason;

  std::vector<std::size_t> invalidations(2);
  std::size_t next_id = 0;
  std::vector<superroc::server::SnapshotEvent> events;
  superroc::server::ContinuationCache cache(
      2, [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
      {
          .restore =
              [](superroc::server::ContinuationState& state,
                 const superroc::server::ContinuationSnapshot& snapshot) {
                dynamic_cast<FakeState&>(state).value =
                    dynamic_cast<const FakeSnapshot&>(snapshot).value;
              },
          .capacity_bytes = [] { return 12; },
          .on_event =
              [&](const superroc::server::SnapshotEvent& event) {
                events.push_back(event);
              },
      });

  {
    auto root = cache.Acquire(
        std::vector<superroc::server::ContinuationToken>{1, 2, 3});
    Expect(root.TryReserveSnapshot(8, 3),
           "initial snapshot fits the byte budget");
    Expect(root.Commit({1, 2, 3}, std::make_unique<FakeSnapshot>(7, 8)) == 8,
           "initial snapshot is retained");
  }
  Expect(cache.retained_snapshot_bytes() == 8,
         "retained bytes account the initial snapshot");

  auto replacement =
      cache.Acquire(std::vector<superroc::server::ContinuationToken>{9, 8, 7});
  Expect(replacement.TryReserveSnapshot(12, 3),
         "reservation evicts stale bytes before snapshot allocation");
  Expect(cache.retained_snapshot_bytes() == 0 &&
             cache.reserved_snapshot_bytes() == 12,
         "eviction transfers budget from retained to reserved bytes");
  Expect(events.size() == 1 &&
             events.front().action == SnapshotEventAction::kRemoved &&
             events.front().reason == SnapshotEventReason::kByteCapacity &&
             events.front().snapshot_bytes == 8 &&
             events.front().token_count == 3,
         "byte-pressure removal reports sanitized reason and dimensions");
  Expect(replacement.Commit({9, 8, 7}, std::make_unique<FakeSnapshot>(9, 12)) ==
             12,
         "reserved replacement is retained");
  Expect(cache.retained_snapshot_bytes() == 12 &&
             cache.reserved_snapshot_bytes() == 0,
         "commit converts the reservation into exact retained bytes");
}

void TestCopiesHeldByTheDiskWriterStayCharged() {
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  for (const bool charge : {false, true}) {
    std::vector<std::size_t> invalidations(2);
    std::size_t next_id = 0;
    superroc::server::ContinuationCache cache(
        2,
        [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
        {.restore = [](superroc::server::ContinuationState&,
                       const superroc::server::ContinuationSnapshot&) {},
         .capacity_bytes = [] { return 100; },
         .on_event = {},
         .room_bytes = {},
         .charge_removed_copies = charge});
    // Room for one copy, and a writer that is still busy with the first.
    std::shared_ptr<const superroc::server::ContinuationSnapshot> writer =
        std::make_shared<FakeSnapshot>(1, 80);
    auto first = cache.Acquire(Tokens{1, 2, 3});
    Expect(first.TryReserveSnapshot(80, 3), "the first copy fits");
    first.Commit({1, 2, 3}, writer);
    auto second = cache.Acquire(Tokens{4, 5, 6});
    const bool while_held = second.TryReserveSnapshot(80, 3);
    if (!charge) {
      Expect(while_held, "elsewhere the older copy gives way at once");
      second.Invalidate();
      continue;
    }
    Expect(!while_held && cache.retained_snapshot_bytes() == 80,
           "a copy the writer holds is not removed to make room");
    // The same prompt again replaces its own copy; the replaced one still
    // counts until the writer is done.
    auto again = cache.Acquire(Tokens{1, 2, 3});
    again.Commit({1, 2, 3}, std::make_unique<FakeSnapshot>(2, 10));
    Expect(!second.TryReserveSnapshot(80, 3), "the replaced copy is charged");
    writer.reset();
    Expect(second.TryReserveSnapshot(80, 3),
           "the memory is free once the writer is done");
    second.Invalidate();
  }
}

void TestHostFloorChargesRemovedWriterCopies() {
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  for (const bool charge : {false, true}) {
    std::vector<std::size_t> invalidations(1);
    std::optional<std::int64_t> room;
    superroc::server::ContinuationCache cache(
        1, [&] { return std::make_unique<FakeState>(0, &invalidations); },
        {.restore = [](superroc::server::ContinuationState&,
                       const superroc::server::ContinuationSnapshot&) {},
         .capacity_bytes = [] { return 100; },
         .on_event = {},
         .room_bytes = [&](std::size_t) { return room; },
         .charge_removed_copies = charge},
        1);
    std::shared_ptr<const superroc::server::ContinuationSnapshot> writer =
        std::make_shared<FakeSnapshot>(1, 60);
    {
      auto first = cache.Acquire(Tokens{1});
      Expect(first.TryReserveSnapshot(60, 1), "seed snapshot fits");
      first.Commit({1}, writer);
    }
    Expect(writer.use_count() == 2, "only cache and disk writer own snapshot");
    room = -60;
    auto next = cache.Acquire(Tokens{2});
    room.reset();
    Expect(cache.retained_snapshot_bytes() == 0 && writer.use_count() == 1,
           "host floor leaves only the disk writer owning the snapshot");
    if (charge) {
      Expect(!next.TryReserveSnapshot(60, 1),
             "host floor eviction must not hide the writer's 60 bytes");
      Expect(next.TryReserveSnapshot(40, 1), "remaining 40 bytes fit exactly");
      next.Invalidate();
      writer.reset();
      auto retry = cache.Acquire(Tokens{2});
      Expect(retry.TryReserveSnapshot(100, 1), "last owner releases all bytes");
    } else {
      Expect(next.TryReserveSnapshot(100, 1), "removed-copy charge disabled");
    }
  }
}

void TestConcurrentReservationsCannotOvercommitBudget() {
  using superroc::server::SnapshotEventAction;
  using superroc::server::SnapshotEventReason;

  std::vector<std::size_t> invalidations(2);
  std::size_t next_id = 0;
  std::vector<superroc::server::SnapshotEvent> events;
  superroc::server::ContinuationCache cache(
      2, [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
      {
          .restore = [](superroc::server::ContinuationState&,
                        const superroc::server::ContinuationSnapshot&) {},
          .capacity_bytes = [] { return 12; },
          .on_event =
              [&](const superroc::server::SnapshotEvent& event) {
                events.push_back(event);
              },
      });

  auto first =
      cache.Acquire(std::vector<superroc::server::ContinuationToken>{1});
  auto second =
      cache.Acquire(std::vector<superroc::server::ContinuationToken>{2});
  Expect(first.TryReserveSnapshot(8, 1),
         "first in-flight snapshot reserves bytes");
  Expect(!second.TryReserveSnapshot(8, 1),
         "second reservation is rejected instead of overcommitting");
  Expect(cache.retained_snapshot_bytes() == 0 &&
             cache.reserved_snapshot_bytes() == 8,
         "only the admitted in-flight reservation is accounted");
  Expect(events.size() == 1 &&
             events.front().action == SnapshotEventAction::kSkipped &&
             events.front().reason == SnapshotEventReason::kByteCapacity &&
             events.front().snapshot_bytes == 8 &&
             events.front().token_count == 1,
         "capacity refusal emits a sanitized skip event");

  second.Commit({2});
  first.Commit({1}, std::make_unique<FakeSnapshot>(1, 8));
  Expect(cache.retained_snapshot_bytes() == 8 &&
             cache.reserved_snapshot_bytes() == 0,
         "completed requests leave no leaked reservation");
}

void TestImpossibleReservationPreservesRetainedEntries() {
  using superroc::server::SnapshotEventAction;
  using superroc::server::SnapshotEventReason;

  std::vector<std::size_t> invalidations(1);
  std::vector<superroc::server::SnapshotEvent> events;
  superroc::server::ContinuationCache cache(
      1, [&] { return std::make_unique<FakeState>(0, &invalidations); },
      {
          .restore =
              [](superroc::server::ContinuationState& state,
                 const superroc::server::ContinuationSnapshot& snapshot) {
                dynamic_cast<FakeState&>(state).value =
                    dynamic_cast<const FakeSnapshot&>(snapshot).value;
              },
          .capacity_bytes = [] { return 8; },
          .on_event =
              [&](const superroc::server::SnapshotEvent& event) {
                events.push_back(event);
              },
      });

  {
    auto root =
        cache.Acquire(std::vector<superroc::server::ContinuationToken>{1, 2});
    Expect(root.TryReserveSnapshot(8, 2), "root fills the byte budget");
    root.Commit({1, 2}, std::make_unique<FakeSnapshot>(7, 8));
  }
  {
    auto oversized =
        cache.Acquire(std::vector<superroc::server::ContinuationToken>{9});
    Expect(!oversized.TryReserveSnapshot(9, 1),
           "snapshot larger than the total budget is rejected");
    oversized.Commit({9});
  }

  Expect(cache.retained_snapshot_bytes() == 8,
         "impossible admission does not evict a useful retained entry");
  Expect(events.size() == 1 &&
             events.front().action == SnapshotEventAction::kSkipped &&
             events.front().reason == SnapshotEventReason::kByteCapacity &&
             events.front().snapshot_bytes == 9,
         "oversized refusal emits one skip and no removal");
  auto extension =
      cache.Acquire(std::vector<superroc::server::ContinuationToken>{1, 2, 3});
  Expect(extension.cache_hit() && extension.cached_tokens() == 2,
         "retained root remains reusable after oversized refusal");
  extension.Invalidate();
}

void TestAbandonedReservationIsReleased() {
  std::vector<std::size_t> invalidations(1);
  superroc::server::ContinuationCache cache(
      1, [&] { return std::make_unique<FakeState>(0, &invalidations); },
      {
          .restore = [](superroc::server::ContinuationState&,
                        const superroc::server::ContinuationSnapshot&) {},
          .capacity_bytes = [] { return 8; },
          .on_event = {},
      });

  {
    auto abandoned =
        cache.Acquire(std::vector<superroc::server::ContinuationToken>{1});
    Expect(abandoned.TryReserveSnapshot(8, 1),
           "abandoned request owns the whole reservation");
  }
  Expect(cache.reserved_snapshot_bytes() == 0,
         "lease destruction releases its in-flight reservation");

  auto retry =
      cache.Acquire(std::vector<superroc::server::ContinuationToken>{2});
  Expect(retry.TryReserveSnapshot(8, 1),
         "released bytes are immediately available to another request");
  retry.Commit({2}, std::make_unique<FakeSnapshot>(2, 8));
}

void TestReservationMismatchSkipsRetentionWithoutFailingCommit() {
  using superroc::server::SnapshotEventAction;
  using superroc::server::SnapshotEventReason;

  std::vector<std::size_t> invalidations(1);
  std::vector<superroc::server::SnapshotEvent> events;
  superroc::server::ContinuationCache cache(
      1, [&] { return std::make_unique<FakeState>(0, &invalidations); },
      {
          .restore = [](superroc::server::ContinuationState&,
                        const superroc::server::ContinuationSnapshot&) {},
          .capacity_bytes = [] { return 16; },
          .on_event =
              [&](const superroc::server::SnapshotEvent& event) {
                events.push_back(event);
              },
      });

  auto lease =
      cache.Acquire(std::vector<superroc::server::ContinuationToken>{4, 5});
  Expect(lease.TryReserveSnapshot(4, 2),
         "snapshot estimate reserves before allocation");
  Expect(lease.Commit({4, 5}, std::make_unique<FakeSnapshot>(1, 8)) == 0,
         "an underestimated snapshot is skipped without failing commit");
  Expect(cache.retained_snapshot_bytes() == 0 &&
             cache.reserved_snapshot_bytes() == 0,
         "mismatch releases the complete reservation");
  Expect(
      events.size() == 1 &&
          events.front().action == SnapshotEventAction::kSkipped &&
          events.front().reason == SnapshotEventReason::kReservationMismatch &&
          events.front().snapshot_bytes == 8 && events.front().token_count == 2,
      "reservation mismatch is observable without prompt content");

  auto retry =
      cache.Acquire(std::vector<superroc::server::ContinuationToken>{4, 5, 6});
  Expect(!retry.cache_hit(), "skipped snapshot is a deterministic cache miss");
  retry.Invalidate();
}

void TestEntryReplacementLogsRemovedSnapshot() {
  using superroc::server::SnapshotEventAction;
  using superroc::server::SnapshotEventReason;

  std::vector<std::size_t> invalidations(1);
  std::vector<superroc::server::SnapshotEvent> events;
  superroc::server::ContinuationCache cache(
      1, [&] { return std::make_unique<FakeState>(0, &invalidations); },
      {
          .restore = [](superroc::server::ContinuationState&,
                        const superroc::server::ContinuationSnapshot&) {},
          .capacity_bytes = [] { return 32; },
          .on_event =
              [&](const superroc::server::SnapshotEvent& event) {
                events.push_back(event);
              },
      });

  {
    auto first =
        cache.Acquire(std::vector<superroc::server::ContinuationToken>{1, 2});
    Expect(first.TryReserveSnapshot(8, 2), "first entry reserves bytes");
    first.Commit({1, 2}, std::make_unique<FakeSnapshot>(1, 8));
  }
  {
    auto second = cache.Acquire(
        std::vector<superroc::server::ContinuationToken>{9, 8, 7});
    Expect(second.TryReserveSnapshot(8, 3), "replacement reserves bytes");
    second.Commit({9, 8, 7}, std::make_unique<FakeSnapshot>(2, 8));
  }

  Expect(events.size() == 1 &&
             events.front().action == SnapshotEventAction::kRemoved &&
             events.front().reason == SnapshotEventReason::kEntryCapacity &&
             events.front().snapshot_bytes == 8 &&
             events.front().token_count == 2,
         "entry replacement logs the removed snapshot dimensions");
  Expect(cache.retained_snapshot_bytes() == 8,
         "entry replacement keeps exact aggregate accounting");
}

void TestRetentionPrefersExtraCopiesUnderPressure() {
  using superroc::server::ContinuationToken;
  using superroc::server::SnapshotPurpose;
  // With three records entry pressure binds; with eight records bytes bind.
  for (const std::size_t records : {3U, 8U}) {
    std::vector<std::size_t> invalidations(1);
    std::size_t created = 0;
    superroc::server::ContinuationCache cache(
        1,
        [&] { return std::make_unique<FakeState>(created++, &invalidations); },
        {.restore =
             [](auto& state, const auto& snapshot) {
               dynamic_cast<FakeState&>(state).value =
                   dynamic_cast<const FakeSnapshot&>(snapshot).value;
             },
         .capacity_bytes = [] { return 24; },
         .on_event = {}},
        records);
    auto save = [&](std::vector<ContinuationToken> tokens,
                    SnapshotPurpose purpose, std::size_t stable = 0) {
      auto lease = cache.Acquire(tokens, {}, {}, {}, true, stable);
      Expect(lease.TryReserveSnapshot(8, tokens.size(), false, purpose),
             "copy is admitted");
      lease.Commit(tokens, std::make_unique<FakeSnapshot>(tokens.front(), 8));
      Expect(cache.retained_snapshot_bytes() <= 24 &&
                 cache.reserved_snapshot_bytes() == 0,
             "retention stays bounded after every publication");
    };
    save({1, 2}, SnapshotPurpose::kContinuation);
    save({1, 2, 3}, SnapshotPurpose::kRetry, 2);
    save({8, 9}, SnapshotPurpose::kContinuation);
    save({6, 7}, SnapshotPurpose::kContinuation);
    for (const auto tag : {1U, 8U, 6U}) {
      auto returned = cache.Acquire(
          std::vector<ContinuationToken>{tag, tag == 1 ? 2U : tag + 1, 0});
      Expect(returned.cached_tokens() == 2 &&
                 dynamic_cast<FakeState&>(returned.state()).value == tag,
             "dropping a retry preserves independent conversation payloads");
      returned.Invalidate();
    }
    auto optional = cache.Acquire(std::vector<ContinuationToken>{4, 5});
    Expect(!optional.TryReserveSnapshot(8, 2, true, SnapshotPurpose::kHistory),
           "an optional copy cannot evict a last useful continuation");
    optional.Invalidate();
    Expect(cache.retained_snapshot_bytes() == 24 && created == 1 &&
               cache.entry_capacity() == records,
           "checkpoint records allocate no extra execution states");

    const std::vector<ContinuationToken> next{1, 2, 9};
    auto advancing = cache.Acquire(next);
    Expect(advancing.TryReserveSnapshot(8, 3, false,
                                        SnapshotPurpose::kContinuation, next),
           "a new boundary can replace its own old boundary under pressure");
    advancing.Commit(next, std::make_unique<FakeSnapshot>(1, 8));
    for (const auto& tokens : {std::vector<ContinuationToken>{1, 2, 9, 0},
                               std::vector<ContinuationToken>{8, 9, 0},
                               std::vector<ContinuationToken>{6, 7, 0}}) {
      auto returned = cache.Acquire(tokens);
      Expect(returned.cached_tokens() == tokens.size() - 1,
             "advancing one conversation does not evict another family's last "
             "checkpoint");
      returned.Invalidate();
    }
  }
}

void TestOptionalPublicationRechecksRecordPressure() {
  using superroc::server::ContinuationToken;
  using superroc::server::SnapshotPurpose;
  std::vector<std::size_t> invalidations(2);
  std::size_t created = 0;
  std::vector<superroc::server::SnapshotEvent> events;
  superroc::server::ContinuationCache cache(
      2, [&] { return std::make_unique<FakeState>(created++, &invalidations); },
      {.restore = [](auto&, const auto&) {},
       .capacity_bytes = [] { return 64; },
       .on_event = [&](const auto& event) { events.push_back(event); }},
      2);
  auto initial = cache.Acquire(std::vector<ContinuationToken>{1});
  Expect(initial.TryReserveSnapshot(8, 1), "first boundary reserves bytes");
  initial.Commit({1}, std::make_unique<FakeSnapshot>(1, 8));

  auto pending = cache.Acquire(std::vector<ContinuationToken>{9});
  Expect(pending.TryReserveSnapshot(8, 1, true, SnapshotPurpose::kHistory),
         "optional capture sees a free record before a peer publishes");
  auto peer = cache.Acquire(std::vector<ContinuationToken>{8});
  Expect(peer.TryReserveSnapshot(8, 1),
         "peer capture fits aggregate reservations");
  peer.Commit({8}, std::make_unique<FakeSnapshot>(8, 8));
  Expect(pending.Commit({9}, std::make_unique<FakeSnapshot>(9, 8)) == 0,
         "optional publication refuses to evict a last copy after concurrent "
         "admission");
  Expect(cache.retained_snapshot_bytes() == 16 &&
             cache.reserved_snapshot_bytes() == 0 && events.size() == 1 &&
             events.front().reason ==
                 superroc::server::SnapshotEventReason::kEntryCapacity,
         "skipped publication releases its reservation and reports record "
         "pressure");
  for (const auto tag : {1U, 8U}) {
    auto returned = cache.Acquire(std::vector<ContinuationToken>{tag, 0});
    Expect(
        returned.cache_hit() && returned.cached_tokens() == 1,
        "concurrent optional publication preserves both continuation families");
    returned.Invalidate();
  }
}

void TestNewConversationReplacesItsOwnHistoryFirst() {
  using superroc::server::ContinuationToken;
  using superroc::server::SnapshotPurpose;
  // Exercise record pressure and byte pressure independently.
  for (const std::size_t records : {4U, 8U}) {
    std::vector<std::size_t> invalidations(1);
    superroc::server::ContinuationCache cache(
        1, [&] { return std::make_unique<FakeState>(0, &invalidations); },
        {.restore = [](auto&, const auto&) {},
         .capacity_bytes = [=] { return records == 4 ? 1024U : 32U; },
         .on_event = {}},
        records);
    const std::vector<ContinuationToken> existing{1, 2};
    auto first = cache.Acquire(existing);
    Expect(first.TryReserveSnapshot(8, existing.size()),
           "the existing conversation fits");
    first.Commit(existing, std::make_unique<FakeSnapshot>(1, 8));

    const std::vector<ContinuationToken> prompt{9, 8, 7, 6};
    auto incoming = cache.Acquire(prompt);
    for (std::size_t count = 1; count != prompt.size(); ++count) {
      std::vector<ContinuationToken> prefix(prompt.begin(),
                                            prompt.begin() + count);
      Expect(incoming.TryReserveSnapshot(8, count, true,
                                         SnapshotPurpose::kHistory),
             "the incoming conversation's intermediate history fits");
      incoming.PublishSnapshot(prefix, std::make_unique<FakeSnapshot>(9, 8),
                               true);
    }
    Expect(incoming.TryReserveSnapshot(8, prompt.size(), false,
                                       SnapshotPurpose::kContinuation, prompt),
           "the new final checkpoint can replace redundant history");
    Expect(incoming.HasSnapshotFor(existing),
           "byte admission preserves another conversation's last checkpoint");
    incoming.Commit(prompt, std::make_unique<FakeSnapshot>(9, 8));

    auto previous = cache.Acquire(existing);
    Expect(previous.cached_tokens() == existing.size(),
           "publication preserves another conversation's last checkpoint");
    previous.Invalidate();
    auto next = cache.Acquire(prompt);
    Expect(next.cached_tokens() == prompt.size(),
           "the incoming conversation retains its new complete checkpoint");
    next.Invalidate();
  }
}

void TestRetryDoesNotDisplaceEarlierHistory() {
  using superroc::server::ContinuationToken;
  using superroc::server::SnapshotPurpose;
  for (const std::size_t records : {3U, 8U}) {
    std::vector<std::size_t> invalidations(1);
    superroc::server::ContinuationCache cache(
        1, [&] { return std::make_unique<FakeState>(0, &invalidations); },
        {.restore = [](auto&, const auto&) {},
         .capacity_bytes = [] { return 24; },
         .on_event = {}},
        records);
    const auto save = [&](std::vector<ContinuationToken> tokens,
                          SnapshotPurpose purpose) {
      auto lease = cache.Acquire(tokens);
      Expect(lease.TryReserveSnapshot(8, tokens.size(), false, purpose),
             "initial checkpoints fit");
      lease.Commit(tokens, std::make_unique<FakeSnapshot>(1, 8));
    };
    save({1}, SnapshotPurpose::kHistory);
    save({1, 2}, SnapshotPurpose::kContinuation);
    save({8}, SnapshotPurpose::kContinuation);
    auto retry = cache.Acquire(std::vector<ContinuationToken>{1, 2, 3});
    Expect(!retry.TryReserveSnapshot(8, 3, true, SnapshotPurpose::kRetry),
           "an exact retry cannot discard the earlier edit checkpoint");
    retry.Invalidate();
    auto edited = cache.Acquire(std::vector<ContinuationToken>{1, 9});
    Expect(edited.cached_tokens() == 1,
           "earlier history remains reusable after skipped retry admission");
    edited.Invalidate();
  }
  std::vector<std::size_t> invalidations(2);
  std::size_t created = 0;
  superroc::server::ContinuationCache cache(
      2, [&] { return std::make_unique<FakeState>(created++, &invalidations); },
      {.restore = [](auto&, const auto&) {},
       .capacity_bytes = [] { return 64; },
       .on_event = {}},
      3);
  for (const auto& tokens : {std::vector<ContinuationToken>{1}, {1, 2}}) {
    auto lease = cache.Acquire(tokens);
    Expect(lease.TryReserveSnapshot(8, tokens.size(), false,
                                    tokens.size() == 1
                                        ? SnapshotPurpose::kHistory
                                        : SnapshotPurpose::kContinuation),
           "history and stable boundary fit before concurrent admission");
    lease.Commit(tokens, std::make_unique<FakeSnapshot>(1, 8));
  }
  auto retry = cache.Acquire(std::vector<ContinuationToken>{1, 2, 3});
  Expect(retry.TryReserveSnapshot(8, 3, true, SnapshotPurpose::kRetry),
         "retry sees a free record before a peer publishes");
  auto peer = cache.Acquire(std::vector<ContinuationToken>{8});
  Expect(peer.TryReserveSnapshot(8, 1), "peer fits aggregate reservations");
  peer.Commit({8}, std::make_unique<FakeSnapshot>(8, 8));
  Expect(
      retry.Commit({1, 2, 3}, std::make_unique<FakeSnapshot>(1, 8)) == 0,
      "retry publication rechecks history priority after concurrent admission");
  auto edited = cache.Acquire(std::vector<ContinuationToken>{1, 9});
  Expect(
      edited.cached_tokens() == 1 && cache.reserved_snapshot_bytes() == 0,
      "concurrent retry publication preserves earlier history and accounting");
  edited.Invalidate();
}

void TestEditedTailReplacementPreservesSharedCheckpoints() {
  std::vector<std::size_t> invalidations(1);
  superroc::server::ContinuationCache cache(
      1, [&] { return std::make_unique<FakeState>(0, &invalidations); },
      {
          .restore = [](superroc::server::ContinuationState&,
                        const superroc::server::ContinuationSnapshot&) {},
          .capacity_bytes = [] { return 64; },
          .on_event = {},
      },
      3);
  for (const std::vector<superroc::server::ContinuationToken>& prompt :
       {std::vector<superroc::server::ContinuationToken>{1},
        {1, 2},
        {1, 2, 3}}) {
    auto lease = cache.Acquire(prompt);
    Expect(lease.TryReserveSnapshot(8, prompt.size()),
           "shared prefix and original tail fit the byte budget");
    lease.Commit(prompt, std::make_unique<FakeSnapshot>(prompt.size(), 8));
  }
  {
    auto edited = cache.Acquire(
        std::vector<superroc::server::ContinuationToken>{1, 2, 9});
    Expect(edited.cached_tokens() == 2, "edited tail reuses the shared prefix");
    Expect(edited.TryReserveSnapshot(8, 3), "new tail fits the byte budget");
    edited.Commit({1, 2, 9}, std::make_unique<FakeSnapshot>(3, 8));
  }
  auto earlier =
      cache.Acquire(std::vector<superroc::server::ContinuationToken>{1, 8});
  Expect(earlier.cached_tokens() == 1,
         "entry pressure replaces the incompatible tail, not the older prefix");
  earlier.Invalidate();
  Expect(cache.retained_snapshot_bytes() == 24,
         "tail replacement preserves exact byte accounting");
}

void TestReplacedSourceDoesNotEvictAnotherBranchTail() {
  std::vector<std::size_t> invalidations(2);
  std::size_t next_id = 0;
  superroc::server::ContinuationCache cache(
      2, [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
      {
          .restore = [](superroc::server::ContinuationState&,
                        const superroc::server::ContinuationSnapshot&) {},
          .capacity_bytes = [] { return 64; },
          .on_event = {},
      },
      3);
  const auto save =
      [&](std::vector<superroc::server::ContinuationToken> prompt) {
        auto lease = cache.Acquire(prompt);
        Expect(lease.TryReserveSnapshot(8, prompt.size()),
               "snapshot fits byte budget");
        lease.Commit(prompt, std::make_unique<FakeSnapshot>(prompt.size(), 8));
      };
  save({1});
  save({8});
  save({8, 2});

  auto pending =
      cache.Acquire(std::vector<superroc::server::ContinuationToken>{1, 3});
  Expect(pending.cached_tokens() == 1, "pending branch reuses its own root");
  // Another execution slot makes the pending request's source the oldest
  // entry, then replaces it. The lease still has the original model state.
  for (const std::vector<superroc::server::ContinuationToken>& prompt :
       {std::vector<superroc::server::ContinuationToken>{8}, {8, 2}}) {
    auto touch = cache.Acquire(prompt);
    touch.Commit({});
  }
  save({7});
  save({7, 5});
  Expect(pending.TryReserveSnapshot(8, 2),
         "pending branch can retain its tail");
  pending.Commit({1, 3}, std::make_unique<FakeSnapshot>(2, 8));

  auto other =
      cache.Acquire(std::vector<superroc::server::ContinuationToken>{7, 5, 6});
  Expect(other.cached_tokens() == 2,
         "a replaced source index cannot identify another conversation's tail");
  other.Invalidate();
}

// The summarised cache lines stay at INFO/WARN; which candidate was rejected,
// and by which guard, is only worth the bytes when the operator asked for it.
void TestCacheCandidateDetailIsDebugTierOnly() {
  const auto run = [](superroc::server::LogLevel level) {
    std::vector<std::size_t> invalidations(1);
    std::size_t next_id = 0;
    const auto previous_level = superroc::server::Logger::Level();
    superroc::server::Logger::SetLevel(level);
    std::ostringstream output;
    auto* previous_sink = std::clog.rdbuf(output.rdbuf());
    {
      superroc::server::ContinuationCache cache(1, [&] {
        return std::make_unique<FakeState>(next_id++, &invalidations);
      });
      const std::vector<superroc::server::ContinuationToken> retained{1, 2, 3};
      const std::vector<superroc::server::ContinuationToken> diverged{9, 8, 7};
      {
        auto lease = cache.Acquire(retained);
        lease.Commit(retained);
      }
      auto other = cache.Acquire(diverged);
      Expect(!other.cache_hit(), "a different prompt cannot reuse the slot");
    }
    std::clog.rdbuf(previous_sink);
    superroc::server::Logger::SetLevel(previous_level);
    return output.str();
  };

  const auto quiet = run(superroc::server::LogLevel::kInfo);
  Expect(quiet.find("event=candidate_skip") == std::string::npos,
         "candidate detail is silent at the default level");
  Expect(quiet.find("event=capture_evicts") == std::string::npos,
         "eviction detail is silent at the default level");

  const auto verbose = run(superroc::server::LogLevel::kDebug);
  Expect(verbose.find("event=candidate_skip index=0 tokens=3 prompt_tokens=3 "
                      "reason=token_prefix") != std::string::npos,
         "debug tier names the rejected candidate and its failing guard");
  Expect(verbose.find("event=capture_evicts index=0 tokens=3") !=
             std::string::npos,
         "debug tier names the checkpoint a capture overwrites");
}

// A waiter that finds every slot busy still reports why each candidate was
// rejected: contention is exactly when that question gets asked, and the
// records used to die with the poll iteration that collected them.
void TestWaitingAcquireReportsCandidateSkips() {
  std::vector<std::size_t> invalidations(1);
  superroc::server::ContinuationCache cache(
      1, [&] { return std::make_unique<FakeState>(0, &invalidations); });
  {
    auto seed = cache.Acquire(
        std::vector<superroc::server::ContinuationToken>{1, 2, 3});
    seed.Commit({1, 2, 3});
  }
  auto busy = cache.Acquire(
      std::vector<superroc::server::ContinuationToken>{1, 2, 3, 4});
  Expect(busy.cache_hit(), "the sole slot is leased to a matching prompt");
  // The lease clears the saved tokens in the live (non-snapshot) mode, so the
  // waiter records the busy slot with zero checkpoint tokens.
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds{200};
  const auto previous_level = superroc::server::Logger::Level();
  superroc::server::Logger::SetLevel(superroc::server::LogLevel::kDebug);
  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  {
    auto waiter = cache.Acquire(
        std::vector<superroc::server::ContinuationToken>{9, 8, 7},
        [&] { return std::chrono::steady_clock::now() >= deadline; });
    Expect(!waiter, "the cancelled waiter never acquires the busy slot");
  }
  std::clog.rdbuf(previous_sink);
  superroc::server::Logger::SetLevel(previous_level);
  const std::string log = output.str();
  Expect(log.find("event=candidate_skip index=0 tokens=0 prompt_tokens=3 "
                  "reason=unavailable") != std::string::npos,
         "a waiter names the guard that rejected the busy candidate");
  std::size_t bursts = 0;
  for (std::size_t at = log.find("event=candidate_skip");
       at != std::string::npos; at = log.find("event=candidate_skip", at + 1)) {
    ++bursts;
  }
  Expect(bursts == 1, "a long wait reports its first record set once");
}

}  // namespace

void TestImageIdentityIsolation() {
  for (const bool snapshot_mode : {false, true}) {
    std::vector<std::size_t> invalidations(2);
    std::size_t next_id = 0;
    superroc::server::ContinuationCache::SnapshotSupport support;
    if (snapshot_mode) {
      support.capacity_bytes = [] { return std::size_t{1024}; };
      support.restore = [](auto& state, const auto& snapshot) {
        dynamic_cast<FakeState&>(state).value =
            dynamic_cast<const FakeSnapshot&>(snapshot).value;
      };
    }
    superroc::server::ContinuationCache cache(
        2,
        [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
        std::move(support));
    const std::vector<superroc::server::ContinuationToken> prompt{1, 248056, 3};
    const std::vector<std::uint8_t> a{1, 2}, b{1, 3};
    const auto save = [&](auto identity, std::size_t value) {
      auto lease = cache.Acquire(prompt, {}, identity);
      Expect(!lease.cache_hit(), "different image is a cold input");
      dynamic_cast<FakeState&>(lease.state()).value = value;
      if (snapshot_mode) {
        Expect(lease.TryReserveSnapshot(sizeof(std::size_t), prompt.size()),
               "snapshot admitted");
        lease.Commit(prompt, std::make_unique<FakeSnapshot>(value));
      } else {
        lease.Commit(prompt);
      }
    };
    save(a, 10);
    save(b, 20);
    for (const auto& [identity, value] :
         std::vector<std::pair<std::vector<std::uint8_t>, std::size_t>>{
             {a, 10}, {b, 20}}) {
      auto lease = cache.Acquire(prompt, {}, identity);
      Expect(lease.cache_hit(), "same image reuses its own prefix");
      Expect(dynamic_cast<FakeState&>(lease.state()).value == value,
             "image state cannot cross requests");
      if (!snapshot_mode)
        lease.Commit(prompt);
    }
    auto text = cache.Acquire(prompt);
    Expect(!text.cache_hit(),
           "literal image-pad text cannot reuse image state");
  }
}

void TestAppendedImagesReuseOnlyCompatiblePrefixes() {
  using namespace superroc::server;
  std::vector<std::size_t> invalidations(2);
  std::size_t next_id = 0;
  ContinuationCache cache(
      2, [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
      {.restore =
           [](auto& state, const auto& snapshot) {
             dynamic_cast<FakeState&>(state).value =
                 dynamic_cast<const FakeSnapshot&>(snapshot).value;
           },
       .capacity_bytes = [] { return 1024; },
       .on_event = {}},
      4);
  const std::vector<ContinuationToken> text{1, 2, 3};
  const std::vector<ContinuationToken> image{1, 2, 3, 248056, 4};
  const std::vector<ContinuationToken> appended{1, 2, 3, 248056, 4, 248056, 5};
  const std::vector<std::uint8_t> a{10}, b{20}, ab{30};
  const std::vector<ContinuationInputPrefix> first{{3, {}}};
  const std::vector<ContinuationInputPrefix> second{{3, {}}, {5, a}};
  {
    auto lease = cache.Acquire(image, {}, a, {}, true, 0, first);
    Expect(lease.TryReserveSnapshot(sizeof(std::size_t), text.size()),
           "image request admits a checkpoint before its first image");
    lease.PublishSnapshot(text, std::make_unique<FakeSnapshot>(7));
    Expect(lease.HasSnapshotFor(text),
           "checkpoint lookup uses the identity at the saved position");
    dynamic_cast<FakeState&>(lease.state()).value = 70;
    lease.Commit({}, {}, image);
  }
  {
    auto lease = cache.Acquire(appended, {}, ab, {}, true, 0, second);
    Expect(lease.cache_hit() && lease.cached_tokens() == image.size() &&
               dynamic_cast<FakeState&>(lease.state()).value == 70,
           "new image reuses the live first-image state");
    Expect(lease.TryReserveSnapshot(sizeof(std::size_t), image.size()),
           "first-image snapshot admitted");
    lease.Commit(image, std::make_unique<FakeSnapshot>(70));
  }
  {
    int attachments = 0;
    auto attach = [&](ContinuationState&) { ++attachments; };
    auto matching = cache.Acquire(appended, {}, ab, attach, true, 0, second);
    auto changed = cache.Acquire(image, {}, b, {}, true, 0, first);
    Expect(matching.cached_tokens() == image.size() &&
               changed.cached_tokens() == text.size(),
           "simultaneous different images choose independent safe frontiers");
    Expect(attachments == 2, "request input is reattached after restoration");
    Expect(dynamic_cast<FakeState&>(matching.state()).value == 70 &&
               dynamic_cast<FakeState&>(changed.state()).value == 7 &&
               dynamic_cast<FakeState&>(matching.state()).id !=
                   dynamic_cast<FakeState&>(changed.state()).id,
           "branches restore separate payloads into separate sessions");
  }
  {
    auto removed = cache.Acquire(image);
    Expect(removed.cached_tokens() == text.size(),
           "removing an image cannot restore its computed embedding state");
  }
  Expect(cache.retained_snapshot_bytes() == 2 * sizeof(std::size_t),
         "prefix identity does not duplicate snapshot payloads");

  // Without an earlier checkpoint, expose token agreement even when image
  // identity makes the available state unusable.
  std::vector<std::size_t> direct_invalidations(1);
  ContinuationCache direct(
      1, [&] { return std::make_unique<FakeState>(0, &direct_invalidations); });
  auto original = direct.Acquire(image, {}, a, {}, true, 0, first);
  original.Commit(image);
  auto changed = direct.Acquire(image, {}, b, {}, true, 0, first);
  Expect(!changed.cache_hit() &&
             changed.lookup().miss_reason == "input_changed" &&
             changed.lookup().common_prefix_tokens == image.size() &&
             changed.lookup().checkpoint_tokens == image.size(),
         "image mismatch diagnostics retain the actual token agreement");
}

void TestNewBranchPreservesSharedSourceUnderBytePressure() {
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  using superroc::server::SnapshotPurpose;
  std::vector<std::size_t> invalidations(1);
  superroc::server::ContinuationCache cache(
      1, [&] { return std::make_unique<FakeState>(0, &invalidations); },
      {
          .restore =
              [](superroc::server::ContinuationState& state,
                 const superroc::server::ContinuationSnapshot& snapshot) {
                dynamic_cast<FakeState&>(state).value =
                    dynamic_cast<const FakeSnapshot&>(snapshot).value;
              },
          .capacity_bytes = [] { return 4 * sizeof(std::size_t); },
          .on_event = {},
      },
      8);
  const auto retain = [&](const Tokens& tokens, std::size_t value) {
    auto lease = cache.Acquire(tokens);
    Expect(lease.TryReserveSnapshot(sizeof(std::size_t), tokens.size(), false,
                                    SnapshotPurpose::kContinuation, tokens),
           "initial checkpoint fits without eviction");
    lease.Commit(tokens, std::make_unique<FakeSnapshot>(value));
  };
  const Tokens unrelated{9, 9, 9};
  const Tokens shared{1, 2, 3};
  retain(unrelated, 9003);
  retain(shared, 1003);
  retain({1, 2, 3, 4, 4}, 2005);
  retain({1, 2, 3, 5, 5}, 3005);

  const Tokens incoming{1, 2, 3, 6, 6};
  auto branch = cache.Acquire(incoming);
  Expect(branch.cache_hit() && branch.cached_tokens() == shared.size() &&
             dynamic_cast<FakeState&>(branch.state()).value == 1003,
         "the new conversation restores the shared branch point");
  Expect(branch.TryReserveSnapshot(sizeof(std::size_t), incoming.size(), false,
                                   SnapshotPurpose::kContinuation, incoming),
         "the new continuation can replace an older unrelated checkpoint");
  branch.Commit(incoming, std::make_unique<FakeSnapshot>(4005));
  Expect(cache.retained_snapshot_bytes() == 4 * sizeof(std::size_t) &&
             cache.reserved_snapshot_bytes() == 0,
         "the new branch stays within the checkpoint byte budget");

  const Tokens next_prompt{1, 2, 3, 7, 7};
  auto next = cache.Acquire(next_prompt);
  Expect(next.cache_hit() && next.cached_tokens() == shared.size() &&
             dynamic_cast<FakeState&>(next.state()).value == 1003,
         "a new branch must not replace the shared source needed by its peers");
  next.Invalidate();
  Expect(cache.CachedPrefixTokens(unrelated) == 0,
         "the oldest unrelated continuation yields to the shared branch point");
}

void TestHostFloorShrinksBelowZero() {
  using superroc::server::SnapshotEventAction;
  using superroc::server::SnapshotEventReason;
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  std::vector<std::size_t> invalidations(1);
  std::size_t next_id = 0;
  std::int64_t room = (std::int64_t)4 << 40;
  std::vector<superroc::server::SnapshotEvent> events;
  superroc::server::ContinuationCache cache(
      1, [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
      {.restore = [](superroc::server::ContinuationState&,
                     const superroc::server::ContinuationSnapshot&) {},
       .capacity_bytes = [] { return 1024; },
       .on_event =
           [&](const superroc::server::SnapshotEvent& e) {
             events.push_back(e);
           },
       .room_bytes = [&](std::size_t) -> std::optional<std::int64_t> {
         return room;
       }},
      8);
  const auto retain = [&](Tokens tokens, std::size_t bytes) {
    auto lease = cache.Acquire(tokens);
    Expect(lease.TryReserveSnapshot(bytes, tokens.size()), "retain fits");
    lease.Commit(tokens, std::make_unique<FakeSnapshot>(1, bytes));
  };
  retain({1, 2, 3}, 200);
  retain({4, 5, 6}, 300);
  room = -150;  // Box is 150 under the floor; used is 500, target 350.
  auto next = cache.Acquire(Tokens{7, 8, 9});
  Expect(cache.retained_snapshot_bytes() == 300, "Acquire evicts the deficit");
  Expect(events.size() == 1 &&
             events[0].action == SnapshotEventAction::kRemoved &&
             events[0].reason == SnapshotEventReason::kHostFloor &&
             events[0].snapshot_bytes == 200,
         "oldest goes first with reason host_floor");
  next.Invalidate();
  room = -400;  // Target is 0: the reserve shrinks everything, then refuses.
  auto tight = cache.Acquire(Tokens{7, 8, 9, 10});
  Expect(!tight.TryReserveSnapshot(100, 4), "nothing fits below the floor");
  Expect(cache.retained_snapshot_bytes() == 0, "reserve shrinks first");
  Expect(events.back().action == SnapshotEventAction::kSkipped &&
             events.back().reason == SnapshotEventReason::kHostFloor,
         "the stop is a host_floor skip");
  tight.Invalidate();
}

void TestHostFloorKeepsItsMinimum() {
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  constexpr std::uint64_t gib = 1ULL << 30;
  constexpr std::size_t conversation = 127'000'000;  // 8K tokens
  constexpr superroc::server::SnapshotFloor floor{.bytes = 20 * gib,
                                                  .minimum = 501'531'648};
  std::vector<std::size_t> invalidations(1);
  std::size_t next_id = 0;
  std::uint64_t available = 60 * gib;
  superroc::server::ContinuationCache cache(
      1, [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
      {.restore = [](superroc::server::ContinuationState&,
                     const superroc::server::ContinuationSnapshot&) {},
       .capacity_bytes = [] { return std::size_t{32} << 30; },
       .on_event = {},
       .room_bytes = [&](std::size_t retained) -> std::optional<std::int64_t> {
         return superroc::server::SnapshotRoom(available, floor, retained);
       }},
      16);
  std::uint32_t next = 1;
  const auto retain = [&] {
    const Tokens tokens{next, next + 1};
    next += 2;
    auto lease = cache.Acquire(tokens);
    if (!lease.TryReserveSnapshot(conversation, tokens.size()))
      return false;
    lease.Commit(tokens, std::make_unique<FakeSnapshot>(1, conversation));
    return true;
  };
  for (int i = 0; i < 8; ++i)
    Expect(retain(), "60 GiB free: every conversation is kept");
  Expect(cache.retained_snapshot_bytes() == 8 * conversation,
         "eight conversations are held");
  // Another program takes memory while the server runs.
  available = 6 * gib;
  Expect(retain() && cache.retained_snapshot_bytes() == 3 * conversation,
         "6 GiB free under a floor of 20 GiB: three stay, the new one too");
  Expect(retain() && cache.retained_snapshot_bytes() == 3 * conversation,
         "and the next one replaces the oldest");
  available = 3 * gib;
  Expect(!retain() && cache.retained_snapshot_bytes() == 0,
         "less than 4 GiB free: nothing is kept");
}

void TestHostFloorSwapsAtZeroRoom() {
  using superroc::server::SnapshotPurpose;
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  std::vector<std::size_t> invalidations(1);
  std::size_t next_id = 0;
  std::int64_t room = (std::int64_t)4 << 40;
  superroc::server::ContinuationCache cache(
      1, [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
      {.restore = [](superroc::server::ContinuationState&,
                     const superroc::server::ContinuationSnapshot&) {},
       .capacity_bytes = [] { return 1024; },
       .on_event = {},
       .room_bytes = [&](std::size_t) -> std::optional<std::int64_t> {
         return room;
       }});
  {
    auto first = cache.Acquire(Tokens{1, 2});
    Expect(first.TryReserveSnapshot(
               64, 2, false, SnapshotPurpose::kContinuation, Tokens{1, 2}),
           "prefill fits while the box has room");
    first.Commit({1, 2}, std::make_unique<FakeSnapshot>(1, 64));
  }
  room = 0;
  Tokens tokens{1, 2};
  for (int turn = 0; turn < 60; ++turn) {
    tokens.push_back(static_cast<std::uint32_t>(turn + 3));
    auto lease = cache.Acquire(tokens);
    Expect(lease.TryReserveSnapshot(64, tokens.size(), false,
                                    SnapshotPurpose::kContinuation, tokens),
           "a full cache at the floor swaps old for new");
    lease.Commit(tokens, std::make_unique<FakeSnapshot>(1, 64));
    Expect(cache.retained_snapshot_bytes() == 64, "retained does not grow");
  }
}

void TestHostFloorBoundedUnderParallelLoad() {
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  std::vector<std::size_t> invalidations(4);
  std::size_t next_id = 0;
  std::int64_t room = (std::int64_t)4 << 40;
  superroc::server::ContinuationCache cache(
      4, [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
      {.restore = [](superroc::server::ContinuationState&,
                     const superroc::server::ContinuationSnapshot&) {},
       .capacity_bytes = [] { return 1024; },
       .on_event = {},
       .room_bytes = [&](std::size_t) -> std::optional<std::int64_t> {
         return room;
       }},
      16);
  for (int family = 0; family < 4; ++family) {
    Tokens seed{static_cast<std::uint32_t>(100 + family), 200};
    auto lease = cache.Acquire(seed);
    Expect(lease.TryReserveSnapshot(64, 2), "parallel prefill fits");
    lease.Commit(seed, std::make_unique<FakeSnapshot>(1, 64));
  }
  room = 0;
  std::vector<std::thread> workers;
  for (int family = 0; family < 4; ++family) {
    workers.emplace_back([&, family] {
      Tokens tokens{static_cast<std::uint32_t>(100 + family), 200};
      for (int turn = 0; turn < 15; ++turn) {
        tokens.push_back(static_cast<std::uint32_t>(turn + 3));
        auto lease = cache.Acquire(tokens);
        if (lease.TryReserveSnapshot(64, tokens.size()))
          lease.Commit(tokens, std::make_unique<FakeSnapshot>(1, 64));
      }
    });
  }
  for (auto& worker : workers)
    worker.join();
  Expect(cache.retained_snapshot_bytes() <= 4 * 64 &&
             cache.reserved_snapshot_bytes() == 0,
         "four sessions at the floor never grow past four copies");
}

void TestRoomReservationsCannotBothAdmit() {
  using superroc::server::SnapshotEventReason;
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  std::vector<std::size_t> invalidations(2);
  std::size_t next_id = 0;
  std::int64_t room = 100;
  std::vector<superroc::server::SnapshotEvent> events;
  superroc::server::ContinuationCache cache(
      2, [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
      {.restore = [](superroc::server::ContinuationState&,
                     const superroc::server::ContinuationSnapshot&) {},
       .capacity_bytes = [] { return 1024; },
       .on_event =
           [&](const superroc::server::SnapshotEvent& e) {
             events.push_back(e);
           },
       .room_bytes = [&](std::size_t) -> std::optional<std::int64_t> {
         return room;
       }});
  auto first = cache.Acquire(Tokens{1});
  auto second = cache.Acquire(Tokens{2});
  Expect(first.TryReserveSnapshot(100, 1), "first consumes the room");
  Expect(!second.TryReserveSnapshot(1, 1), "second sees no room");
  Expect(
      events.size() == 1 && events[0].reason == SnapshotEventReason::kHostFloor,
      "the refusal is a host_floor skip");
  first.Invalidate();
  second.Invalidate();
  // Both sessions hold leases, then reserve at once: exactly one wins.
  auto held_a = cache.Acquire(Tokens{1});
  auto held_b = cache.Acquire(Tokens{2});
  std::atomic<int> admitted{0};
  std::thread one([&] {
    if (held_a.TryReserveSnapshot(100, 1))
      ++admitted;
  });
  std::thread two([&] {
    if (held_b.TryReserveSnapshot(100, 1))
      ++admitted;
  });
  one.join();
  two.join();
  Expect(admitted == 1, "two sessions racing for one room admit exactly one");
}

void TestUnreadableRoomKeepsMainBehaviour() {
  using superroc::server::SnapshotEventAction;
  using superroc::server::SnapshotEventReason;
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  const auto scenario = [](bool with_reader,
                           std::vector<superroc::server::SnapshotEvent>*
                               events) {
    std::vector<std::size_t> invalidations(1);
    std::size_t next_id = 0;
    superroc::server::ContinuationCache cache(
        1,
        [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
        {.restore = [](superroc::server::ContinuationState&,
                       const superroc::server::ContinuationSnapshot&) {},
         .capacity_bytes = [] { return 64; },
         .on_event =
             [&](const superroc::server::SnapshotEvent& e) {
               events->push_back(e);
             },
         .room_bytes =
             with_reader
                 ? superroc::server::ContinuationCache::SnapshotRoomBytes(
                       [](std::size_t) -> std::optional<std::int64_t> {
                         return std::nullopt;
                       })
                 : superroc::server::ContinuationCache::SnapshotRoomBytes{}});
    auto fill = cache.Acquire(Tokens{1, 2});
    Expect(fill.TryReserveSnapshot(64, 2), "static cap admits one copy");
    fill.Commit({1, 2}, std::make_unique<FakeSnapshot>(1, 64));
    auto extra = cache.Acquire(Tokens{3, 4});
    Expect(!extra.TryReserveSnapshot(65, 2),
           "static cap refuses what cannot fit");
    return cache.retained_snapshot_bytes();
  };
  std::vector<superroc::server::SnapshotEvent> unreadable, absent;
  Expect(scenario(true, &unreadable) == 64, "unreadable room retains the copy");
  Expect(scenario(false, &absent) == 64, "absent reader retains the copy");
  Expect(unreadable.size() == absent.size() && !unreadable.empty(),
         "both runs emit the same events");
  for (std::size_t i = 0; i < unreadable.size(); ++i) {
    const auto& a = unreadable[i];
    const auto& b = absent[i];
    Expect(a.action == b.action && a.reason == b.reason &&
               a.snapshot_bytes == b.snapshot_bytes &&
               a.token_count == b.token_count &&
               a.retained_snapshot_bytes == b.retained_snapshot_bytes &&
               a.reserved_snapshot_bytes == b.reserved_snapshot_bytes &&
               a.capacity_bytes == b.capacity_bytes,
           "unreadable room is byte-for-byte main");
    Expect(a.reason != SnapshotEventReason::kHostFloor,
           "no host_floor without a readable floor");
  }
  Expect(unreadable.back().action == SnapshotEventAction::kSkipped &&
             unreadable.back().reason == SnapshotEventReason::kByteCapacity,
         "the static-cap stop keeps its main reason");
}

void TestFloorDeficitChargedOnce() {
  using superroc::server::SnapshotEventAction;
  using superroc::server::SnapshotEventReason;
  using superroc::server::SnapshotPurpose;
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  // 27B-sized copies (3.1 GB) with the box 1 GB under the floor. Fake sizes:
  // no memory is allocated. Room turns negative after the Acquire so the
  // counts below cover the reserve path only.
  constexpr std::size_t kCopy = std::size_t{3100} << 20;
  constexpr std::int64_t kDeficit = std::int64_t{1} << 30;
  const auto scenario = [&](int retained_copies) {
    std::vector<std::size_t> invalidations(1);
    std::size_t next_id = 0;
    std::int64_t room = (std::int64_t)4 << 40;
    std::vector<superroc::server::SnapshotEvent> events;
    superroc::server::ContinuationCache cache(
        1,
        [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
        {.restore = [](superroc::server::ContinuationState&,
                       const superroc::server::ContinuationSnapshot&) {},
         .capacity_bytes = [] { return std::size_t{32} << 30; },
         .on_event =
             [&](const superroc::server::SnapshotEvent& e) {
               events.push_back(e);
             },
         .room_bytes = [&](std::size_t) -> std::optional<std::int64_t> {
           return room;
         }},
        8);
    for (int copy = 0; copy < retained_copies; ++copy) {
      Tokens seed{static_cast<std::uint32_t>(100 + copy), 200};
      auto lease = cache.Acquire(seed);
      Expect(lease.TryReserveSnapshot(kCopy, seed.size(), false,
                                      SnapshotPurpose::kContinuation, seed),
             "27B-sized copies fit while the box has room");
      lease.Commit(seed, std::make_unique<FakeSnapshot>(1, kCopy));
    }
    auto next = cache.Acquire(Tokens{7, 8, 9});
    room = -kDeficit;
    const bool admitted = next.TryReserveSnapshot(
        kCopy, 3, false, SnapshotPurpose::kContinuation, Tokens{7, 8, 9});
    std::size_t removed = 0;
    bool all_host_floor = true;
    for (const auto& event : events) {
      if (event.action != SnapshotEventAction::kRemoved)
        continue;
      ++removed;
      all_host_floor =
          all_host_floor && event.reason == SnapshotEventReason::kHostFloor;
    }
    const std::size_t retained = cache.retained_snapshot_bytes();
    const std::size_t reserved = cache.reserved_snapshot_bytes();
    next.Invalidate();
    return std::tuple{admitted, removed, all_host_floor, retained, reserved};
  };
  {
    const auto [admitted, removed, all_host_floor, retained, reserved] =
        scenario(4);
    Expect(admitted, "four retained admit the new copy");
    Expect(removed == 2,
           "exactly two evicted: the shrink frees one and the fit credits it");
    Expect(all_host_floor, "both evictions carry reason host_floor");
    Expect(retained == 2 * kCopy && reserved == kCopy,
           "two retained plus the new reservation");
  }
  {
    const auto [admitted, removed, all_host_floor, retained, reserved] =
        scenario(2);
    Expect(admitted, "two retained still admit the new copy");
    Expect(removed == 2 && retained == 0 && reserved == kCopy,
           "both old copies yield to the new reservation");
    Expect(all_host_floor, "both evictions carry reason host_floor");
  }
}

void TestAcquireShrinkKeepsRequestOwnCopy() {
  using superroc::server::SnapshotEventAction;
  using superroc::server::SnapshotEventReason;
  using superroc::server::SnapshotPurpose;
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  std::vector<std::size_t> invalidations(1);
  std::size_t next_id = 0;
  std::int64_t room = (std::int64_t)4 << 40;
  std::vector<superroc::server::SnapshotEvent> events;
  superroc::server::ContinuationCache cache(
      1, [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
      {.restore = [](superroc::server::ContinuationState&,
                     const superroc::server::ContinuationSnapshot&) {},
       .capacity_bytes = [] { return std::size_t{32} << 30; },
       .on_event =
           [&](const superroc::server::SnapshotEvent& e) {
             events.push_back(e);
           },
       .room_bytes = [&](std::size_t) -> std::optional<std::int64_t> {
         return room;
       }},
      8);
  const auto retain = [&](Tokens tokens) {
    auto lease = cache.Acquire(tokens);
    Expect(lease.TryReserveSnapshot(200, tokens.size(), false,
                                    SnapshotPurpose::kContinuation, tokens),
           "family checkpoints fit while the box has room");
    lease.Commit(tokens, std::make_unique<FakeSnapshot>(1, 200));
  };
  retain({9, 9, 9});  // Family Y, oldest.
  retain({1, 2});     // Family X, short prefix.
  retain({1, 2, 3});  // Family X, long prefix, newest.
  room = -250;        // Used is 600, target 350: the shrink evicts two copies.
  auto next = cache.Acquire(Tokens{1, 2, 3, 4});
  Expect(next.cache_hit() && next.cached_tokens() == 3,
         "the request still restores its own family under the floor");
  Expect(cache.retained_snapshot_bytes() == 200,
         "two copies evicted, one kept");
  Expect(events.size() == 2 &&
             events[0].action == SnapshotEventAction::kRemoved &&
             events[0].token_count == 3 &&
             events[1].action == SnapshotEventAction::kRemoved &&
             events[1].token_count == 2 &&
             events[0].reason == SnapshotEventReason::kHostFloor &&
             events[1].reason == SnapshotEventReason::kHostFloor,
         "the other family goes first, then the shorter prefix");
  Expect(cache.CachedPrefixTokens(Tokens{9, 9, 9}) == 0,
         "the other family's copy is gone");
  Expect(cache.CachedPrefixTokens(Tokens{1, 2, 3}) == 3,
         "the longest prefix of this prompt survives");
  next.Invalidate();
}

void TestAcquireShrinkProtectsBoundaryRestoreSource() {
  // The Acquire shrink ranks with the lookup's own predicate —
  // the entry's identity must match the input identity at the entry's
  // length, and pass the stable-prefix rule. A checkpoint saved before an
  // image keeps that boundary's identity, so the request that restores
  // from it evicts it last; a copy the lookup cannot restore gets no
  // protection.
  using superroc::server::ContinuationInputPrefix;
  using superroc::server::SnapshotEventAction;
  using superroc::server::SnapshotEventReason;
  using superroc::server::SnapshotPurpose;
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  using Bytes = std::vector<std::uint8_t>;
  const Tokens mid{1, 2, 3, 248056, 4};
  const Tokens appended{1, 2, 3, 248056, 4, 248056, 5};
  const Bytes pre{10}, first{20}, complete{30}, ya{40}, yb{50};
  const std::vector<ContinuationInputPrefix> prefixes{{3, pre}, {5, first}};
  {  // The boundary copy is this request's restore source: evicted last.
    std::vector<std::size_t> invalidations(1);
    std::size_t next_id = 0;
    std::int64_t room = (std::int64_t)4 << 40;
    std::vector<superroc::server::SnapshotEvent> events;
    superroc::server::ContinuationCache cache(
        1,
        [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
        {.restore = [](superroc::server::ContinuationState&,
                       const superroc::server::ContinuationSnapshot&) {},
         .capacity_bytes = [] { return std::size_t{32} << 30; },
         .on_event =
             [&](const superroc::server::SnapshotEvent& e) {
               events.push_back(e);
             },
         .room_bytes = [&](std::size_t) -> std::optional<std::int64_t> {
           return room;
         }},
        8);
    const auto retain = [&](Tokens tokens, const Bytes& identity,
                            std::span<const ContinuationInputPrefix> px) {
      auto lease = cache.Acquire(tokens, {}, identity, {}, true, 0, px);
      Expect(lease.TryReserveSnapshot(200, tokens.size(), false,
                                      SnapshotPurpose::kContinuation, tokens),
             "checkpoints fit while the box has room");
      lease.Commit(tokens, std::make_unique<FakeSnapshot>(1, 200));
    };
    retain(mid, complete, prefixes);  // Oldest, identity `first` at 5 tokens.
    retain({9, 9}, ya, {});
    retain({8, 8, 8}, yb, {});
    room = -150;  // Used is 600, target 450: the shrink evicts one copy.
    auto next = cache.Acquire(appended, {}, complete, {}, true, 0, prefixes);
    Expect(next.cache_hit() && next.cached_tokens() == mid.size(),
           "the request still restores its boundary copy under the floor");
    Expect(cache.retained_snapshot_bytes() == 400, "one copy evicted");
    Expect(events.size() == 1 &&
               events[0].action == SnapshotEventAction::kRemoved &&
               events[0].token_count == 2 &&
               events[0].reason == SnapshotEventReason::kHostFloor,
           "an unrelated copy goes first, not the restore source");
    Expect(cache.CachedPrefixTokens(appended, complete, prefixes) == mid.size(),
           "the boundary copy survives");
    next.Invalidate();
    room = -500;  // Target is 0: everything goes, the source last.
    auto last = cache.Acquire(appended, {}, complete, {}, true, 0, prefixes);
    Expect(!last.cache_hit(), "nothing left to restore from");
    Expect(events.size() == 3 && events[1].token_count == 3 &&
               events[2].token_count == mid.size() &&
               events[2].reason == SnapshotEventReason::kHostFloor,
           "the restore source is evicted last");
    Expect(cache.retained_snapshot_bytes() == 0,
           "the shrink empties the cache");
    last.Invalidate();
  }
  {  // Past the stable boundary with no fallback the lookup cannot restore
    // the copy, so the shrink protects nothing: the oldest copy goes. The
    // copies are captured with no stable prefix (their entries carry
    // stable 0); only the pressured request sets one.
    std::vector<std::size_t> invalidations(1);
    std::size_t next_id = 0;
    std::int64_t room = (std::int64_t)4 << 40;
    std::vector<superroc::server::SnapshotEvent> events;
    superroc::server::ContinuationCache cache(
        1,
        [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
        {.restore = [](superroc::server::ContinuationState&,
                       const superroc::server::ContinuationSnapshot&) {},
         .capacity_bytes = [] { return std::size_t{32} << 30; },
         .on_event =
             [&](const superroc::server::SnapshotEvent& e) {
               events.push_back(e);
             },
         .room_bytes = [&](std::size_t) -> std::optional<std::int64_t> {
           return room;
         }},
        8);
    {
      auto lease = cache.Acquire(mid, {}, complete, {}, true, 0, prefixes);
      Expect(lease.TryReserveSnapshot(200, mid.size()), "boundary copy fits");
      lease.Commit(mid, std::make_unique<FakeSnapshot>(1, 200));
    }
    {
      auto lease = cache.Acquire(Tokens{9, 9, 9}, {}, ya);
      Expect(lease.TryReserveSnapshot(200, 3), "other copy fits");
      lease.Commit(Tokens{9, 9, 9}, std::make_unique<FakeSnapshot>(2, 200));
    }
    room = -150;  // Used is 400, target 250: the shrink evicts one copy.
    auto next = cache.Acquire(appended, {}, complete, {}, true, 3, prefixes);
    Expect(!next.cache_hit(),
           "past the stable boundary the copy is not restorable");
    Expect(events.size() == 1 &&
               events[0].action == SnapshotEventAction::kRemoved &&
               events[0].token_count == mid.size() &&
               events[0].reason == SnapshotEventReason::kHostFloor,
           "the unrestorable copy is evicted, oldest first");
    Expect(cache.CachedPrefixTokens(Tokens{9, 9, 9}, ya) == 3,
           "the other family's copy survives");
    next.Invalidate();
  }
}

void TestSharedPiecesCountedOnce() {
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  static int piece_storage;
  const void* piece = &piece_storage;
  std::vector<std::size_t> invalidations(1);
  std::size_t next_id = 0;
  superroc::server::ContinuationCache cache(
      1, [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
      {.restore = [](superroc::server::ContinuationState&,
                     const superroc::server::ContinuationSnapshot&) {},
       .capacity_bytes = [] { return 300; },
       .on_event = {}},
      8);
  const auto retain = [&](const Tokens& tokens) {
    auto snapshot = std::make_shared<FakeSnapshot>(tokens.size(), 100);
    snapshot->shared.push_back({piece, 80});
    auto lease = cache.Acquire(tokens);
    Expect(lease.TryReserveSnapshot(100, tokens.size()),
           "a shared snapshot reserves its full size");
    lease.Commit(tokens, std::move(snapshot));
  };
  retain({1});
  retain({2});
  retain({3});
  Expect(cache.retained_snapshot_bytes() == 140,
         "three 100-byte snapshots sharing one 80-byte piece retain 140");
  {
    auto lease = cache.Acquire(Tokens{9});
    Expect(lease.TryReserveSnapshot(170, 1),
           "pressure retires the oldest copy to make room");
    Expect(cache.retained_snapshot_bytes() == 120,
           "removing the first copy frees only its own 20 bytes");
    lease.SkipSnapshot(superroc::server::SnapshotEventReason::kByteCapacity,
                       170, 1);
  }
  {
    auto lease = cache.Acquire(Tokens{8});
    Expect(lease.TryReserveSnapshot(280, 1),
           "pressure retires the remaining copies to make room");
    Expect(cache.retained_snapshot_bytes() == 0,
           "removing every copy frees the shared piece too");
    lease.SkipSnapshot(superroc::server::SnapshotEventReason::kByteCapacity,
                       280, 1);
  }
  Expect(cache.retained_snapshot_bytes() == 0, "nothing is retained");
}

void TestSharedFamilyOutlastsUnsharedUnderSameCapacity() {
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  static int piece_storage;
  const void* piece = &piece_storage;
  const auto support = superroc::server::ContinuationCache::SnapshotSupport{
      .restore = [](superroc::server::ContinuationState&,
                    const superroc::server::ContinuationSnapshot&) {},
      .capacity_bytes = [] { return 300; },
      .on_event = {}};
  {
    std::vector<std::size_t> invalidations(1);
    std::size_t next_id = 0;
    superroc::server::ContinuationCache cache(
        1,
        [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
        support, 16);
    for (std::size_t length = 1; length <= 10; ++length) {
      Tokens tokens(length);
      for (std::size_t i = 0; i < length; ++i)
        tokens[i] = static_cast<superroc::server::ContinuationToken>(i + 1);
      auto snapshot = std::make_shared<FakeSnapshot>(length, 40);
      snapshot->shared.push_back({piece, 32});
      auto lease = cache.Acquire(tokens);
      Expect(lease.TryReserveSnapshot(40, tokens.size()),
             "a shared family member reserves its full size");
      lease.Commit(tokens, std::move(snapshot));
    }
    Tokens longest(10);
    for (std::size_t i = 0; i < 10; ++i)
      longest[i] = static_cast<superroc::server::ContinuationToken>(i + 1);
    Expect(cache.retained_snapshot_bytes() == 112,
           "ten 40-byte snapshots sharing one 32-byte piece retain 112");
    Expect(cache.CachedPrefixTokens(longest) == 10,
           "every member of the shared family is retained");
  }
  {
    std::vector<std::size_t> invalidations(1);
    std::size_t next_id = 0;
    superroc::server::ContinuationCache cache(
        1,
        [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
        support, 16);
    for (std::size_t length = 1; length <= 10; ++length) {
      Tokens tokens(length);
      for (std::size_t i = 0; i < length; ++i)
        tokens[i] = static_cast<superroc::server::ContinuationToken>(i + 1);
      auto lease = cache.Acquire(tokens);
      Expect(lease.TryReserveSnapshot(40, tokens.size()),
             "an unshared snapshot reserves its full size");
      lease.Commit(tokens, std::make_shared<FakeSnapshot>(length, 40));
    }
    Expect(cache.CachedPrefixTokens(Tokens{1}) == 0,
           "ten unshared snapshots do not all fit in 300 bytes");
  }
}

void TestInvalidSharedPiecesChargedInFull() {
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  static int piece_a_storage;
  static int piece_b_storage;
  const void* piece_a = &piece_a_storage;
  const void* piece_b = &piece_b_storage;
  const auto support = superroc::server::ContinuationCache::SnapshotSupport{
      .restore = [](superroc::server::ContinuationState&,
                    const superroc::server::ContinuationSnapshot&) {},
      .capacity_bytes = [] { return 500; },
      .on_event = {}};
  const auto retain = [](auto& cache, const Tokens& tokens,
                         std::shared_ptr<FakeSnapshot> snapshot) {
    const std::size_t bytes = snapshot->PayloadBytes();
    auto lease = cache.Acquire(tokens);
    Expect(lease.TryReserveSnapshot(bytes, tokens.size()),
           "an invalid snapshot still reserves its full size");
    lease.Commit(tokens, std::move(snapshot));
  };
  {
    // Pieces summing past the snapshot size: no sharing, full charge.
    std::vector<std::size_t> invalidations(1);
    std::size_t next_id = 0;
    superroc::server::ContinuationCache cache(
        1,
        [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
        support, 8);
    auto bad = std::make_shared<FakeSnapshot>(1, 100);
    bad->shared.push_back({piece_a, 60});
    bad->shared.push_back({piece_b, 60});
    retain(cache, {1}, std::move(bad));
    Expect(cache.retained_snapshot_bytes() == 100,
           "pieces past the snapshot size are charged in full");
    auto next = std::make_shared<FakeSnapshot>(2, 100);
    next->shared.push_back({piece_a, 40});
    retain(cache, {2}, std::move(next));
    Expect(cache.retained_snapshot_bytes() == 200,
           "a discarded piece is not shared with a later snapshot");
  }
  {
    // One id named twice: no sharing, full charge.
    std::vector<std::size_t> invalidations(1);
    std::size_t next_id = 0;
    superroc::server::ContinuationCache cache(
        1,
        [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
        support, 8);
    auto bad = std::make_shared<FakeSnapshot>(1, 100);
    bad->shared.push_back({piece_a, 40});
    bad->shared.push_back({piece_a, 40});
    retain(cache, {1}, std::move(bad));
    Expect(cache.retained_snapshot_bytes() == 100,
           "a repeated piece id is charged in full");
    auto next = std::make_shared<FakeSnapshot>(2, 100);
    next->shared.push_back({piece_a, 40});
    retain(cache, {2}, std::move(next));
    Expect(cache.retained_snapshot_bytes() == 200,
           "a discarded piece is not shared with a later snapshot");
  }
}

void TestExactReplacementKeepsSharedPiece() {
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  using superroc::server::SnapshotPurpose;
  static int piece_storage;
  const void* piece = &piece_storage;
  std::vector<std::size_t> invalidations(1);
  std::size_t next_id = 0;
  superroc::server::ContinuationCache cache(
      1, [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
      {.restore = [](superroc::server::ContinuationState&,
                     const superroc::server::ContinuationSnapshot&) {},
       .capacity_bytes = [] { return 300; },
       .on_event = {}},
      8);
  const Tokens tokens{1, 2, 3};
  {
    auto snapshot = std::make_shared<FakeSnapshot>(1, 100);
    snapshot->shared.push_back({piece, 80});
    auto lease = cache.Acquire(tokens);
    Expect(lease.TryReserveSnapshot(100, tokens.size()),
           "the first copy reserves its full size");
    lease.Commit(tokens, std::move(snapshot));
  }
  Expect(cache.retained_snapshot_bytes() == 100, "the first copy is retained");
  {
    auto snapshot = std::make_shared<FakeSnapshot>(2, 100);
    snapshot->shared.push_back({piece, 80});
    auto lease = cache.Acquire(tokens);
    Expect(lease.TryReserveSnapshot(100, tokens.size(), false,
                                    SnapshotPurpose::kContinuation, tokens),
           "the replacement reserves its full size");
    lease.Commit(tokens, std::move(snapshot));
  }
  Expect(cache.retained_snapshot_bytes() == 100,
         "replacing an exact prefix keeps the shared piece counted once");
  {
    const Tokens longer{1, 2, 3, 4};
    auto snapshot = std::make_shared<FakeSnapshot>(3, 100);
    snapshot->shared.push_back({piece, 80});
    auto lease = cache.Acquire(longer);
    Expect(lease.TryReserveSnapshot(100, longer.size()),
           "an extension reserves its full size");
    lease.Commit(longer, std::move(snapshot));
  }
  Expect(cache.retained_snapshot_bytes() == 120,
         "the extension adds only its own 20 bytes");
}

void TestShrinkTakesTheCopyThatReallyFreesBytes() {
  // Eight checkpoints of one family share a 90 MB piece and hold 1 MB of
  // their own each; an unrelated checkpoint holds 50 MB. Reclaiming 40 MB
  // takes the unrelated copy: a family member frees 1 MB, so the old
  // oldest-first rule would have carried on until the piece came loose
  // with the family's last member.
  using superroc::server::SnapshotEventAction;
  using superroc::server::SnapshotEventReason;
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  const auto scenario = [](bool unrelated_first) {
    using superroc::server::ContinuationToken;
    constexpr std::size_t kMib = std::size_t{1} << 20;
    constexpr std::size_t kPiece = 90 * kMib;
    constexpr std::size_t kOwn = kMib;
    constexpr std::size_t kUnrelated = 50 * kMib;
    static int piece_storage;
    const void* piece = &piece_storage;
    std::vector<std::size_t> invalidations(1);
    std::size_t next_id = 0;
    std::int64_t room = (std::int64_t)4 << 40;
    std::vector<superroc::server::SnapshotEvent> events;
    superroc::server::ContinuationCache cache(
        1,
        [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
        {.restore = [](superroc::server::ContinuationState&,
                       const superroc::server::ContinuationSnapshot&) {},
         .capacity_bytes = [] { return std::size_t{32} << 30; },
         .on_event =
             [&](const superroc::server::SnapshotEvent& e) {
               events.push_back(e);
             },
         .room_bytes = [&](std::size_t) -> std::optional<std::int64_t> {
           return room;
         }},
        16);
    const auto retain_unrelated = [&](const Tokens& tokens) {
      auto lease = cache.Acquire(tokens);
      Expect(lease.TryReserveSnapshot(kUnrelated, tokens.size()),
             "the unrelated checkpoint fits while the box has room");
      lease.Commit(tokens, std::make_shared<FakeSnapshot>(1, kUnrelated));
    };
    const auto retain_family = [&](const Tokens& tokens) {
      auto snapshot = std::make_shared<FakeSnapshot>(2, kOwn + kPiece);
      snapshot->shared.push_back({piece, kPiece});
      auto lease = cache.Acquire(tokens);
      Expect(lease.TryReserveSnapshot(kOwn + kPiece, tokens.size()),
             "a family checkpoint fits while the box has room");
      lease.Commit(tokens, std::move(snapshot));
    };
    const Tokens unrelated{300, 301};
    const auto member_tokens = [](std::size_t member) {
      const ContinuationToken head =
          static_cast<ContinuationToken>(100 + member);
      const ContinuationToken tail =
          static_cast<ContinuationToken>(200 + member);
      return Tokens{head, tail};
    };
    if (unrelated_first)
      retain_unrelated(unrelated);
    for (std::size_t member = 0; member < 8; ++member)
      retain_family(member_tokens(member));
    if (!unrelated_first)
      retain_unrelated(unrelated);
    Expect(cache.retained_snapshot_bytes() == kUnrelated + 8 * kOwn + kPiece,
           "the family's shared piece is counted once");
    room = -(std::int64_t)(40 * kMib);  // 40 MB short of the floor.
    auto probe = cache.Acquire(Tokens{900, 901, 902});
    Expect(events.size() == 1 &&
               events.front().action == SnapshotEventAction::kRemoved &&
               events.front().reason == SnapshotEventReason::kHostFloor &&
               events.front().snapshot_bytes == kUnrelated,
           "exactly the unrelated copy goes, and only that one");
    Expect(cache.retained_snapshot_bytes() == 8 * kOwn + kPiece,
           "the removal freed the deficit and the loop ended");
    for (std::size_t member = 0; member < 8; ++member) {
      const Tokens tokens = member_tokens(member);
      Expect(cache.CachedPrefixTokens(tokens) == tokens.size(),
             "a family member is still retained");
    }
    Expect(cache.CachedPrefixTokens(unrelated) == 0,
           "the unrelated copy is gone");
    probe.Invalidate();
  };
  scenario(true);   // The unrelated copy is the oldest: it goes either way.
  scenario(false);  // The family is older: only the reclaimable rule keeps it.
}

void TestShrinkWithoutSharedPiecesKeepsOldestOrder() {
  // Without shared pieces a copy's reclaimable bytes are its whole size.
  // Equal-sized copies then cannot be reordered by the quarter rule: either
  // every copy clears the bar or none does, and both leave the old rule,
  // the oldest copy of the lowest class. The copy of that rule below
  // predicts every removal of a seeded run of 200 commits.
  using superroc::server::SnapshotEventAction;
  using superroc::server::SnapshotEventReason;
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  constexpr std::size_t kCommits = 200;
  constexpr std::size_t kCopy = 200;
  std::vector<std::size_t> invalidations(1);
  std::size_t next_id = 0;
  std::int64_t room = (std::int64_t)4 << 40;
  std::vector<superroc::server::SnapshotEvent> events;
  superroc::server::ContinuationCache cache(
      1, [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
      {.restore = [](superroc::server::ContinuationState&,
                     const superroc::server::ContinuationSnapshot&) {},
       .capacity_bytes = [] { return std::size_t{32} << 30; },
       .on_event =
           [&](const superroc::server::SnapshotEvent& e) {
             events.push_back(e);
           },
       .room_bytes = [&](std::size_t) -> std::optional<std::int64_t> {
         return room;
       }},
      256);
  std::mt19937 rng(20261226u);
  // The seed: 200 unrelated checkpoints, one copy each, a distinct first
  // token and a distinct length per checkpoint. No checkpoint ranks above
  // another, and the length names every removal.
  std::vector<std::size_t> oldest_first;  // Commit order is age order.
  for (std::size_t i = 0; i < kCommits; ++i) {
    Tokens tokens(i + 1);
    for (std::size_t t = 0; t < tokens.size(); ++t)
      tokens[t] = static_cast<superroc::server::ContinuationToken>(
          t == 0 ? 1000 + i : 1 + rng() % 900);
    auto lease = cache.Acquire(tokens);
    Expect(lease.TryReserveSnapshot(kCopy, tokens.size()),
           "seeded checkpoints fit while the box has room");
    lease.Commit(tokens, std::make_shared<FakeSnapshot>(1, kCopy));
    oldest_first.push_back(tokens.size());
  }
  Expect(cache.retained_snapshot_bytes() == kCommits * kCopy,
         "the whole seed is retained");
  // The old rule the cache used before: within the lowest class the oldest
  // retained copy goes. Every checkpoint here is in one class.
  const auto expect_old_rule = [&](std::size_t token_count) {
    Expect(!oldest_first.empty(), "the old rule still has a copy to remove");
    Expect(oldest_first.front() == token_count,
           "the removal matches the old rule's oldest copy");
    oldest_first.erase(oldest_first.begin());
  };
  const auto drain = [&] {
    for (const auto& event : events) {
      if (event.action == SnapshotEventAction::kRemoved)
        expect_old_rule(event.token_count);
    }
    events.clear();
  };
  room = 400;  // The reserve path makes room out of the box's own room.
  {
    auto probe = cache.Acquire(Tokens{9000, 9001});
    Expect(probe.TryReserveSnapshot(1000, 2),
           "three copies make room for the reservation");
    Expect(cache.retained_snapshot_bytes() == (kCommits - 3) * kCopy,
           "the reserve removed three copies");
    probe.SkipSnapshot(SnapshotEventReason::kByteCapacity, 1000, 2);
  }
  drain();
  room = -1000;  // The Acquire path evicts the box's own deficit.
  auto probe = cache.Acquire(Tokens{9000, 9001, 9002});
  Expect(cache.retained_snapshot_bytes() == (kCommits - 8) * kCopy,
         "the shrink removed five more copies");
  drain();
  probe.Invalidate();
}

void TestShrinkFreesTheSharedPieceItself() {
  // Four checkpoints hold nothing of their own; all of them share one
  // 90 MB piece. Reclaiming the piece itself takes every holder: the first
  // three removals free nothing, the last one frees the piece and the loop
  // ends at its target instead of stopping short of it.
  using superroc::server::SnapshotEventAction;
  using superroc::server::SnapshotEventReason;
  using Tokens = std::vector<superroc::server::ContinuationToken>;
  constexpr std::size_t kMib = std::size_t{1} << 20;
  constexpr std::size_t kPiece = 90 * kMib;
  static int piece_storage;
  const void* piece = &piece_storage;
  std::vector<std::size_t> invalidations(1);
  std::size_t next_id = 0;
  std::int64_t room = (std::int64_t)4 << 40;
  std::vector<superroc::server::SnapshotEvent> events;
  superroc::server::ContinuationCache cache(
      1, [&] { return std::make_unique<FakeState>(next_id++, &invalidations); },
      {.restore = [](superroc::server::ContinuationState&,
                     const superroc::server::ContinuationSnapshot&) {},
       .capacity_bytes = [] { return std::size_t{32} << 30; },
       .on_event =
           [&](const superroc::server::SnapshotEvent& e) {
             events.push_back(e);
           },
       .room_bytes = [&](std::size_t) -> std::optional<std::int64_t> {
         return room;
       }},
      16);
  const auto retain = [&](const Tokens& tokens) {
    auto snapshot = std::make_shared<FakeSnapshot>(1, kPiece);
    snapshot->shared.push_back({piece, kPiece});
    auto lease = cache.Acquire(tokens);
    Expect(lease.TryReserveSnapshot(kPiece, tokens.size()),
           "a holder of the shared piece fits");
    lease.Commit(tokens, std::move(snapshot));
  };
  retain({10});
  retain({20, 21});
  retain({30, 31, 32});
  retain({40, 41, 42, 43});
  Expect(cache.retained_snapshot_bytes() == kPiece,
         "the shared piece is counted once");
  room = 0;  // The reserve must find the piece's bytes in the box's room.
  {
    auto probe = cache.Acquire(Tokens{900, 901});
    Expect(probe.TryReserveSnapshot(kPiece, 1),
           "removing every holder frees the piece itself");
    Tokens order;
    for (const auto& event : events) {
      if (event.action == SnapshotEventAction::kRemoved)
        order.push_back(static_cast<superroc::server::ContinuationToken>(
            event.token_count));
    }
    Expect(order == Tokens{1, 2, 3, 4},
           "the holders go oldest first until the piece comes loose");
    Expect(cache.retained_snapshot_bytes() == 0,
           "the last holder freed the piece and the loop ended");
    probe.SkipSnapshot(SnapshotEventReason::kByteCapacity, kPiece, 1);
  }
  Expect(cache.reserved_snapshot_bytes() == 0, "the reservation is released");
  room = (std::int64_t)4 << 40;
  retain({50, 51, 52, 53, 54});
  Expect(cache.retained_snapshot_bytes() == kPiece,
         "the freed piece is charged again to the next holder");
}

int main() {
  TestAppendedImagesReuseOnlyCompatiblePrefixes();
  TestImageIdentityIsolation();
  TestColdMissThenExactExtensionHit();
  TestDivergenceInvalidatesOldState();
  TestUncommittedLeaseIsInvalidated();
  TestLongestAvailablePrefixWins();
  TestWaitingAcquireCanBeCancelled();
  TestSnapshotCanBranchIntoTwoIndependentStateSlots();
  TestBoundSnapshot(false);
  TestBoundSnapshot(true);
  TestBoundSnapshotPressure();
  TestBorrowedSnapshotPrefersAvailableOwner();
  TestBorrowedSnapshotKeepsOwnersLiveFrontier();
  TestBorrowedSnapshotRetryReplacesOwnersReply();
  TestCachedPrefixTokensPeeksWithoutLeasing();
  TestBranchPointOutlivesOlderTurnsUnderPressure();
  TestNewBranchPreservesSharedSourceUnderBytePressure();
  TestLearnedBranchPointOutlivesItsOlderBranch();
  TestDeeperLearnedBranchPointSupersedesShallower();
  TestRestoredSharedPrefixOutlivesFrozenFrontiers();
  TestByteCapacityEvictsBeforeSnapshotAllocation();
  TestCopiesHeldByTheDiskWriterStayCharged();
  TestHostFloorChargesRemovedWriterCopies();
  TestConcurrentReservationsCannotOvercommitBudget();
  TestImpossibleReservationPreservesRetainedEntries();
  TestAbandonedReservationIsReleased();
  TestReservationMismatchSkipsRetentionWithoutFailingCommit();
  TestEntryReplacementLogsRemovedSnapshot();
  TestRetentionPrefersExtraCopiesUnderPressure();
  TestOptionalPublicationRechecksRecordPressure();
  TestNewConversationReplacesItsOwnHistoryFirst();
  TestRetryDoesNotDisplaceEarlierHistory();
  TestEditedTailReplacementPreservesSharedCheckpoints();
  TestReplacedSourceDoesNotEvictAnotherBranchTail();
  TestCacheCandidateDetailIsDebugTierOnly();
  TestWaitingAcquireReportsCandidateSkips();
  TestHostFloorShrinksBelowZero();
  TestHostFloorKeepsItsMinimum();
  TestHostFloorSwapsAtZeroRoom();
  TestHostFloorBoundedUnderParallelLoad();
  TestRoomReservationsCannotBothAdmit();
  TestUnreadableRoomKeepsMainBehaviour();
  TestFloorDeficitChargedOnce();
  TestAcquireShrinkKeepsRequestOwnCopy();
  TestAcquireShrinkProtectsBoundaryRestoreSource();
  TestSharedPiecesCountedOnce();
  TestSharedFamilyOutlastsUnsharedUnderSameCapacity();
  TestInvalidSharedPiecesChargedInFull();
  TestExactReplacementKeepsSharedPiece();
  TestShrinkTakesTheCopyThatReallyFreesBytes();
  TestShrinkWithoutSharedPiecesKeepsOldestOrder();
  TestShrinkFreesTheSharedPieceItself();
  std::cout << "All continuation cache tests passed\n";
  return 0;
}
