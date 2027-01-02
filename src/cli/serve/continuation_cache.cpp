#include "src/cli/serve/continuation_cache.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/cli/serve/logging.hpp"

namespace superroc::server {

namespace {

constexpr auto kCancellationPollInterval = std::chrono::milliseconds{10};

bool IsPrefix(std::span<const ContinuationToken> prefix,
              std::span<const ContinuationToken> tokens) {
  return prefix.size() <= tokens.size() &&
         std::equal(prefix.begin(), prefix.end(), tokens.begin());
}

bool IsContinuation(SnapshotPurpose purpose) {
  return purpose == SnapshotPurpose::kContinuation ||
         purpose == SnapshotPurpose::kBranchPoint;
}

int MaxRemovalPriority(SnapshotPurpose purpose) {
  switch (purpose) {
    case SnapshotPurpose::kRetry:
      return 0;
    case SnapshotPurpose::kHistory:
      return 1;
    case SnapshotPurpose::kContinuation:
    case SnapshotPurpose::kBranchPoint:
      return 3;
  }
  return 0;
}

/// base + room clamped to [0, SIZE_MAX]. A negative room past zero means
/// the box is that far under the floor, so the target is zero.
std::size_t ClampRoomSum(std::size_t base, std::int64_t room) {
  if (room >= 0) {
    const auto headroom = static_cast<std::uint64_t>(room);
    const auto spare = std::numeric_limits<std::size_t>::max() - base;
    return base +
           (headroom > spare ? spare : static_cast<std::size_t>(headroom));
  }
  const auto deficit = room == std::numeric_limits<std::int64_t>::min()
                           ? static_cast<std::uint64_t>(
                                 std::numeric_limits<std::int64_t>::max()) +
                                 1
                           : static_cast<std::uint64_t>(-room);
  return deficit > base ? 0 : base - static_cast<std::size_t>(deficit);
}

/// Reads live room before the mutex is taken. Any failure keeps main's
/// static-capacity behaviour: the floor never breaks a request.
std::optional<std::int64_t> ReadSnapshotRoom(
    const ContinuationCache::SnapshotSupport& support,
    std::size_t retained_bytes) {
  if (!support.room_bytes)
    return std::nullopt;
  try {
    return support.room_bytes(retained_bytes);
  } catch (...) {
    return std::nullopt;
  }
}

void EmitSnapshotEvents(const ContinuationCache::SnapshotEventSink& sink,
                        std::span<const SnapshotEvent> events) noexcept {
  if (!sink) {
    return;
  }
  for (const auto& event : events) {
    try {
      sink(event);
    } catch (...) {
      // Cache observability must never affect request execution.
      continue;
    }
  }
}

}  // namespace

struct ContinuationCache::Entry {
  explicit Entry(std::unique_ptr<ContinuationState> model_state)
      : state(std::move(model_state)) {}

  std::unique_ptr<ContinuationState> state;
  std::shared_ptr<const ContinuationSnapshot> snapshot;
  std::vector<ContinuationToken> tokens;
  std::vector<std::uint8_t> input_identity;
  std::vector<ContinuationToken> live_tokens;
  std::vector<std::uint8_t> live_identity;
  std::size_t snapshot_bytes{0};
  std::vector<ContinuationSnapshot::SharedPiece> pieces;
  std::size_t own_bytes{0};
  std::size_t stable_prefix_tokens{0};
  SnapshotPurpose purpose{SnapshotPurpose::kContinuation};
  std::uint64_t state_last_used{0};
  std::uint64_t snapshot_last_used{0};
  bool available{true};
  bool valid{false};
  bool dirty{false};
};

struct ContinuationCache::Impl {
  std::vector<std::unique_ptr<Entry>> entries;
  std::size_t state_count{0};
  SnapshotSupport snapshot_support;
  mutable std::mutex mutex;
  std::condition_variable condition;
  std::uint64_t clock{0};
  std::size_t snapshot_capacity_bytes{0};
  std::size_t retained_snapshot_bytes{0};
  std::size_t reserved_snapshot_bytes{0};
  /// Removed copies that something else still holds; see
  /// SnapshotSupport::charge_removed_copies.
  struct HeldCopy {
    std::weak_ptr<const ContinuationSnapshot> snapshot;
    std::size_t bytes;
  };
  std::vector<HeldCopy> held_copies;

  [[nodiscard]] bool snapshot_mode() const noexcept {
    return static_cast<bool>(snapshot_support.restore);
  }

  [[nodiscard]] std::size_t RowOwner(const Entry& entry,
                                     bool available_only) const noexcept {
    for (std::size_t i = 0; i < state_count; ++i) {
      const auto& slot = *entries[i];
      if ((!available_only || slot.available) &&
          entry.snapshot->PrefersState(*slot.state))
        return i;
    }
    return entries.size();
  }

  [[nodiscard]] bool Restorable(const Entry& entry) const noexcept {
    return !entry.snapshot || !entry.snapshot->BoundToState() ||
           RowOwner(entry, true) != entries.size();
  }

  /// Whether removing this copy gives its memory back at once.
  [[nodiscard]] bool RemovalFreesMemory(const Entry& entry) const noexcept {
    return !snapshot_support.charge_removed_copies ||
           entry.snapshot.use_count() <= 1;
  }

  /// Takes the copy out of its entry. The caller lowers the retained bytes.
  [[nodiscard]] std::shared_ptr<const ContinuationSnapshot> TakeSnapshot(
      Entry& entry) {
    if (!RemovalFreesMemory(entry))
      held_copies.push_back({entry.snapshot, entry.snapshot_bytes});
    return std::move(entry.snapshot);
  }

  /// Shared pieces live in the map below, counted once however many retained
  /// entries hold them. Own bytes are per entry. A removed copy still held
  /// elsewhere keeps its full size here, even while a retained entry counts
  /// the same piece: the double count stays conservative, never an
  /// over-retention.
  struct Piece {
    std::size_t bytes{0};
    std::size_t users{0};
  };
  std::unordered_map<const void*, Piece> pieces;

  /// Adds the entry's charged bytes: its own bytes plus each shared piece
  /// the cache does not already count.
  void Charge(Entry& entry) {
    retained_snapshot_bytes += entry.own_bytes;
    for (const auto& piece : entry.pieces) {
      Piece& slot = pieces[piece.id];
      if (slot.users++ == 0) {
        slot.bytes = piece.bytes;
        retained_snapshot_bytes += piece.bytes;
      }
    }
  }

  /// Drops the entry's charged bytes, erasing pieces nobody else holds.
  /// Returns the bytes freed; the entry is retired even when that is 0.
  std::size_t Discharge(Entry& entry) {
    std::size_t freed = entry.own_bytes;
    for (const auto& piece : entry.pieces) {
      const auto it = pieces.find(piece.id);
      if (it == pieces.end())
        continue;
      if (--it->second.users == 0) {
        freed += it->second.bytes;
        pieces.erase(it);
      }
    }
    entry.pieces.clear();
    entry.own_bytes = 0;
    retained_snapshot_bytes -= freed;
    return freed;
  }

  /// Bytes this removal would give back now: the entry's own bytes plus the
  /// bytes of pieces no other retained entry holds. A piece shared with a
  /// peer stays until the peer goes too, so ranking only by age can pick a
  /// victim that frees almost nothing.
  [[nodiscard]] std::size_t Reclaimable(const Entry& entry) const {
    std::size_t bytes = entry.own_bytes;
    for (const auto& piece : entry.pieces) {
      const auto it = pieces.find(piece.id);
      if (it != pieces.end() && it->second.users == 1)
        bytes += it->second.bytes;
    }
    return bytes;
  }

  /// Bytes of removed copies whose memory is still in use.
  [[nodiscard]] std::size_t HeldBytes() {
    std::erase_if(held_copies,
                  [](const auto& held) { return held.snapshot.expired(); });
    std::size_t bytes = 0;
    for (const auto& held : held_copies)
      bytes += held.bytes;
    return bytes;
  }

  // Rank extra copies before the last useful checkpoint of a prefix family.
  // Exact tokens and input identity, not client IDs or hashes, establish that
  // another continuation can keep the family reusable after this removal.
  /// A continuation that two retained continuations extend and then diverge
  /// after is the prefix they share, such as a system prompt. No copy
  /// replaces it, so it is never ranked as redundant. A learned branch point
  /// stays one after the older branch is gone: a client that rewrote the
  /// prompt there, such as a chat bridge replaying its last user message
  /// without metadata, diverges there again. A deeper learned branch point of
  /// the same family supersedes it.
  [[nodiscard]] bool IsBranchPoint(std::size_t candidate) const {
    const auto& entry = *entries[candidate];
    if (entry.snapshot->BoundToState() || !IsContinuation(entry.purpose))
      return false;
    bool learned = entry.purpose == SnapshotPurpose::kBranchPoint;
    std::optional<ContinuationToken> next;
    for (std::size_t other = state_count; other < entries.size(); ++other) {
      const auto& peer = *entries[other];
      if (other == candidate || !peer.valid || peer.snapshot->BoundToState() ||
          !IsContinuation(peer.purpose) ||
          peer.input_identity != entry.input_identity ||
          peer.tokens.size() <= entry.tokens.size() ||
          !IsPrefix(entry.tokens, peer.tokens))
        continue;
      if (peer.purpose == SnapshotPurpose::kBranchPoint)
        learned = false;
      const auto token = peer.tokens[entry.tokens.size()];
      if (next.has_value() && *next != token)
        return true;
      next = token;
    }
    return learned;
  }

  // A light copy may displace a portable prefix only when it saves
  // at least a quarter of the prompt and the prefix is not shared.
  [[nodiscard]] auto RemovableFor(bool bound,
                                  std::span<const ContinuationToken> incoming,
                                  std::span<const std::uint8_t> input_identity,
                                  std::size_t token_count) const {
    return [this, bound, incoming, input_identity,
            token_count](std::size_t candidate) {
      const auto& entry = *entries[candidate];
      return !bound || entry.snapshot->BoundToState() ||
             (entry.tokens.size() < incoming.size() &&
              entry.tokens.size() * 4 <= token_count * 3 &&
              std::ranges::equal(entry.input_identity, input_identity) &&
              IsPrefix(entry.tokens, incoming) && !IsBranchPoint(candidate));
    };
  }

  /// A prompt that restores `source` and then differs from a deeper retained
  /// checkpoint or live frontier of the same family branches at `source`, as
  /// conversations sharing a system prompt do. Later conversations restore
  /// it as well, so it is learned like a published branch point; otherwise a
  /// grid checkpoint stays history and yields to any frontier frozen later.
  /// A prompt inside the deeper tokens retries it and teaches nothing.
  [[nodiscard]] bool RestoreDiverges(
      std::size_t source, std::span<const ContinuationToken> prompt) const {
    const auto& entry = *entries[source];
    if (entry.snapshot->BoundToState())
      return false;
    if (entry.purpose != SnapshotPurpose::kHistory &&
        entry.purpose != SnapshotPurpose::kContinuation)
      return false;
    const auto diverges = [&](const auto& tokens, const auto& identity) {
      if (identity != entry.input_identity ||
          tokens.size() <= entry.tokens.size() ||
          !IsPrefix(entry.tokens, tokens))
        return false;
      const auto common = static_cast<std::size_t>(
          std::ranges::mismatch(tokens, prompt).in1 - tokens.begin());
      return common < std::min(tokens.size(), prompt.size());
    };
    return std::ranges::any_of(entries, [&](const auto& peer) {
      return (peer->valid && peer->snapshot &&
              !peer->snapshot->BoundToState() &&
              diverges(peer->tokens, peer->input_identity)) ||
             diverges(peer->live_tokens, peer->live_identity);
    });
  }

  [[nodiscard]] int RemovalPriority(
      std::size_t candidate, std::span<const ContinuationToken> incoming = {},
      std::span<const std::uint8_t> incoming_identity = {}) const {
    const auto& entry = *entries[candidate];
    if (entry.snapshot->BoundToState())
      return 0;
    if (IsBranchPoint(candidate))
      return 3;
    // A new continuation also makes its own earlier copies redundant. During
    // cold prefill those may all be history snapshots, so no retained
    // continuation yet exists to protect another conversation's last copy.
    if (entry.tokens.size() < incoming.size() &&
        std::ranges::equal(entry.input_identity, incoming_identity) &&
        IsPrefix(entry.tokens, incoming)) {
      if (entry.purpose == SnapshotPurpose::kRetry)
        return 0;
      return entry.purpose == SnapshotPurpose::kHistory ? 1 : 2;
    }
    for (std::size_t other = state_count; other < entries.size(); ++other) {
      const auto& peer = *entries[other];
      if (other == candidate || !peer.valid || peer.snapshot->BoundToState() ||
          !IsContinuation(peer.purpose) ||
          peer.input_identity != entry.input_identity)
        continue;
      if (entry.purpose == SnapshotPurpose::kRetry &&
          peer.tokens.size() <= entry.stable_prefix_tokens &&
          IsPrefix(peer.tokens, entry.tokens))
        return 0;
      if (entry.purpose == SnapshotPurpose::kHistory &&
          (IsPrefix(entry.tokens, peer.tokens) ||
           IsPrefix(peer.tokens, entry.tokens)))
        return 1;
      if (IsContinuation(entry.purpose) &&
          peer.tokens.size() > entry.tokens.size() &&
          IsPrefix(entry.tokens, peer.tokens))
        return 2;
    }
    return 3;
  }
};

ContinuationCache::Lease::Lease(ContinuationCache* cache, std::size_t index,
                                bool cache_hit, std::size_t cached_tokens,
                                std::size_t source_index,
                                std::size_t restored_snapshot_bytes,
                                double restore_ms) noexcept
    : cache_(cache),
      index_(index),
      cache_hit_(cache_hit),
      cached_tokens_(cached_tokens),
      source_index_(source_index),
      restored_snapshot_bytes_(restored_snapshot_bytes),
      restore_ms_(restore_ms) {}

ContinuationCache::Lease::~Lease() {
  Invalidate();
}

ContinuationCache::Lease::Lease(Lease&& other) noexcept
    : cache_(std::exchange(other.cache_, nullptr)),
      index_(std::exchange(other.index_, 0)),
      cache_hit_(std::exchange(other.cache_hit_, false)),
      cached_tokens_(std::exchange(other.cached_tokens_, 0)),
      source_index_(std::exchange(other.source_index_, 0)),
      restored_snapshot_bytes_(
          std::exchange(other.restored_snapshot_bytes_, 0)),
      restore_ms_(std::exchange(other.restore_ms_, 0.0)),
      restored_from_disk_(std::exchange(other.restored_from_disk_, false)),
      reserved_snapshot_bytes_(
          std::exchange(other.reserved_snapshot_bytes_, 0)),
      snapshot_purpose_(other.snapshot_purpose_),
      prompt_tokens_(std::exchange(other.prompt_tokens_, 0)),
      stable_prefix_tokens_(std::exchange(other.stable_prefix_tokens_, 0)),
      input_identity_(std::move(other.input_identity_)),
      input_prefixes_(std::move(other.input_prefixes_)),
      lookup_(std::exchange(other.lookup_, {})) {}

ContinuationCache::Lease& ContinuationCache::Lease::operator=(
    Lease&& other) noexcept {
  if (this != &other) {
    Invalidate();
    cache_ = std::exchange(other.cache_, nullptr);
    index_ = std::exchange(other.index_, 0);
    cache_hit_ = std::exchange(other.cache_hit_, false);
    cached_tokens_ = std::exchange(other.cached_tokens_, 0);
    source_index_ = std::exchange(other.source_index_, 0);
    restored_snapshot_bytes_ = std::exchange(other.restored_snapshot_bytes_, 0);
    restore_ms_ = std::exchange(other.restore_ms_, 0.0);
    restored_from_disk_ = std::exchange(other.restored_from_disk_, false);
    reserved_snapshot_bytes_ = std::exchange(other.reserved_snapshot_bytes_, 0);
    snapshot_purpose_ = other.snapshot_purpose_;
    prompt_tokens_ = std::exchange(other.prompt_tokens_, 0);
    stable_prefix_tokens_ = std::exchange(other.stable_prefix_tokens_, 0);
    input_identity_ = std::move(other.input_identity_);
    input_prefixes_ = std::move(other.input_prefixes_);
    lookup_ = std::exchange(other.lookup_, {});
  }
  return *this;
}

ContinuationState& ContinuationCache::Lease::state() const {
  if (cache_ == nullptr) {
    throw std::logic_error("continuation cache lease is empty");
  }
  return cache_->StateAt(index_);
}

void ContinuationCache::Lease::AdoptRestoredPrefix(std::size_t cached_tokens,
                                                   std::size_t restored_bytes,
                                                   double restore_ms) {
  if (cache_ == nullptr) {
    throw std::logic_error("continuation cache lease is empty");
  }
  if ((cache_hit_ && cached_tokens <= cached_tokens_) || cached_tokens == 0 ||
      restored_bytes == 0 || restore_ms < 0.0) {
    throw std::invalid_argument(
        "invalid lower-tier continuation restore metrics");
  }
  cache_hit_ = true;
  cached_tokens_ = cached_tokens;
  restored_snapshot_bytes_ = restored_bytes;
  restore_ms_ = restore_ms;
  restored_from_disk_ = true;
  lookup_ = {};
}

bool ContinuationCache::Lease::TryReserveSnapshot(
    std::size_t snapshot_bytes, std::size_t token_count, bool preserve_source,
    SnapshotPurpose purpose,
    std::span<const ContinuationToken> replacement_prefix, bool bound) {
  if (cache_ == nullptr) {
    throw std::logic_error("continuation cache lease is empty");
  }
  if (reserved_snapshot_bytes_ != 0) {
    throw std::logic_error(
        "continuation cache lease already has a snapshot reservation");
  }
  if (!cache_->ReserveSnapshot(source_index_, snapshot_bytes, token_count,
                               preserve_source, purpose, replacement_prefix,
                               InputIdentity(token_count), bound)) {
    return false;
  }
  reserved_snapshot_bytes_ = snapshot_bytes;
  snapshot_purpose_ = purpose;
  return true;
}

void ContinuationCache::Lease::SkipSnapshot(SnapshotEventReason reason,
                                            std::size_t snapshot_bytes,
                                            std::size_t token_count) noexcept {
  if (cache_ == nullptr) {
    return;
  }
  cache_->SkipSnapshot(reserved_snapshot_bytes_, reason, snapshot_bytes,
                       token_count);
  reserved_snapshot_bytes_ = 0;
}

std::size_t ContinuationCache::Lease::Commit(
    std::vector<ContinuationToken> tokens,
    std::shared_ptr<const ContinuationSnapshot> snapshot,
    std::vector<ContinuationToken> live_tokens) {
  if (cache_ == nullptr) {
    throw std::logic_error("continuation cache lease is empty");
  }
  const auto stable_prefix =
      tokens.size() == prompt_tokens_ ? stable_prefix_tokens_ : 0;
  const auto identity = InputIdentity(tokens.size());
  const auto live_identity = InputIdentity(live_tokens.size());
  const std::size_t retained = cache_->Commit(
      index_, source_index_, reserved_snapshot_bytes_, std::move(tokens),
      std::move(snapshot), {identity.begin(), identity.end()},
      std::move(live_tokens), {live_identity.begin(), live_identity.end()},
      true, nullptr, stable_prefix, snapshot_purpose_);
  cache_ = nullptr;
  reserved_snapshot_bytes_ = 0;
  return retained;
}

std::size_t ContinuationCache::Lease::PublishSnapshot(
    std::vector<ContinuationToken> tokens,
    std::shared_ptr<const ContinuationSnapshot> snapshot,
    bool preserve_source) {
  if (cache_ == nullptr)
    throw std::logic_error("continuation cache lease is empty");
  const auto identity = InputIdentity(tokens.size());
  const auto retained = cache_->Commit(
      index_, source_index_, reserved_snapshot_bytes_, std::move(tokens),
      std::move(snapshot), {identity.begin(), identity.end()}, {}, {}, false,
      preserve_source ? nullptr : &source_index_, 0, snapshot_purpose_);
  reserved_snapshot_bytes_ = 0;
  return retained;
}

void ContinuationCache::Lease::Invalidate() noexcept {
  if (cache_ != nullptr) {
    cache_->Invalidate(index_, reserved_snapshot_bytes_);
    cache_ = nullptr;
    reserved_snapshot_bytes_ = 0;
  }
}

ContinuationCache::ContinuationCache(std::size_t capacity,
                                     const StateFactory& factory,
                                     SnapshotSupport snapshot_support,
                                     std::size_t snapshot_capacity)
    : impl_(std::make_unique<Impl>()) {
  if (capacity == 0) {
    throw std::invalid_argument(
        "continuation cache capacity must be at least one");
  }
  if (!factory) {
    throw std::invalid_argument(
        "continuation cache state factory must be callable");
  }
  impl_->snapshot_support = std::move(snapshot_support);
  impl_->state_count = capacity;

  const auto record_count =
      snapshot_capacity == 0 ? capacity : snapshot_capacity;
  if (impl_->snapshot_mode() &&
      record_count > std::numeric_limits<std::size_t>::max() - capacity)
    throw std::invalid_argument("continuation checkpoint capacity overflows");
  const auto entry_count =
      impl_->snapshot_mode() ? capacity + record_count : capacity;
  impl_->entries.reserve(entry_count);
  for (std::size_t index = 0; index < capacity; ++index) {
    auto state = factory();
    if (state == nullptr) {
      throw std::runtime_error(
          "continuation cache state factory returned null");
    }
    impl_->entries.push_back(std::make_unique<Entry>(std::move(state)));
  }
  // Extra immutable checkpoints share the same byte budget. They do not
  // allocate model sessions and must never be selected as execution slots.
  for (std::size_t index = capacity; index < entry_count; ++index) {
    auto entry = std::make_unique<Entry>(nullptr);
    entry->available = false;
    impl_->entries.push_back(std::move(entry));
  }
  if (impl_->snapshot_mode() && impl_->snapshot_support.capacity_bytes) {
    try {
      impl_->snapshot_capacity_bytes = impl_->snapshot_support.capacity_bytes();
    } catch (...) {
      impl_->snapshot_capacity_bytes = 0;
    }
  }
}

ContinuationCache::~ContinuationCache() = default;

bool ContinuationCache::Lease::HasSnapshotFor(
    std::span<const ContinuationToken> tokens) const {
  if (!cache_)
    return false;
  const std::lock_guard lock(cache_->impl_->mutex);
  return std::ranges::any_of(cache_->impl_->entries, [&](const auto& source) {
    return source->valid && source->snapshot &&
           !source->snapshot->BoundToState() &&
           std::ranges::equal(source->input_identity,
                              InputIdentity(tokens.size())) &&
           std::ranges::equal(source->tokens, tokens);
  });
}

ContinuationCache::Lease ContinuationCache::Acquire(
    std::span<const ContinuationToken> prompt,
    const CancellationCheck& is_cancelled,
    std::span<const std::uint8_t> input_identity,
    const std::function<void(ContinuationState&)>& prepare_state,
    bool reuse_prompt, std::size_t stable_prefix_tokens,
    std::span<const ContinuationInputPrefix> input_prefixes) {
  if (stable_prefix_tokens > prompt.size())
    throw std::invalid_argument("stable cache prefix exceeds prompt length");
  std::size_t previous = 0;
  for (const auto& prefix : input_prefixes) {
    if (prefix.token_count < previous || prefix.token_count > prompt.size())
      throw std::invalid_argument("input identity boundaries are invalid");
    previous = prefix.token_count;
  }
  const auto matches_input = [&](const auto& identity, std::size_t count) {
    return std::ranges::equal(
        identity, PrefixInputIdentity(input_identity, input_prefixes, count));
  };
  // Sampled once per Acquire: re-reading the atomic on every candidate would
  // cost more than the scan itself when the debug tier is off.
  const bool debug_cache = Logger::Enabled(LogLevel::kDebug);
  // Debug records are collected while the mutex is held and emitted after it
  // is released: the timestamp and stderr write in Logger::Debug must not
  // serialize every other Acquire() behind this one. The buffer is hoisted so
  // a wait does not repeat the allocation under the mutex on every poll.
  struct CandidateSkip {
    std::size_t index;
    std::size_t tokens;
    std::string_view reason;
  };
  std::vector<CandidateSkip> skipped;
  if (debug_cache) {
    // `entries` is fixed once the cache is constructed, so the capacity can be
    // reserved without the mutex.
    skipped.reserve(impl_->entries.size());
  }
  // A wait reports its first non-empty record set once: the set is stable
  // while every slot stays busy, and a long wait must not repeat it on every
  // 10ms poll.
  bool wait_reported = false;
  // A box that fell under the floor gets memory back at this seat's next
  // request. Idle seats do not shrink. The shrink resolves the complete
  // identity per entry, as the lookup does.
  ShrinkSnapshotsToRoom(
      ReadSnapshotRoom(impl_->snapshot_support, retained_snapshot_bytes()),
      prompt, input_identity, impl_->entries.size(), true,
      /*acquire_ranking=*/true, input_prefixes, stable_prefix_tokens);
  const auto emit_candidate_skips = [&](const auto& records) {
    for (const auto& skip : records) {
      Logger::Debug("cache",
                    "event=candidate_skip index=" + std::to_string(skip.index) +
                        " tokens=" + std::to_string(skip.tokens) +
                        " prompt_tokens=" + std::to_string(prompt.size()) +
                        " reason=" + std::string(skip.reason));
    }
  };
  while (true) {
    std::vector<std::shared_ptr<const ContinuationSnapshot>> expired;
    std::vector<SnapshotEvent> removed;
    std::unique_lock<std::mutex> lock(impl_->mutex);

    const std::size_t no_entry = impl_->entries.size();
    skipped.clear();
    for (std::size_t i = impl_->state_count; i < no_entry; ++i) {
      auto& entry = *impl_->entries[i];
      if (!entry.valid || !entry.snapshot->BoundToState() ||
          impl_->RowOwner(entry, false) != no_entry)
        continue;
      if (debug_cache)
        skipped.push_back({i, entry.tokens.size(), "rows_gone"});
      expired.push_back(impl_->TakeSnapshot(entry));
      impl_->Discharge(entry);
      entry.valid = false;
      removed.push_back({SnapshotEventAction::kRemoved,
                         SnapshotEventReason::kRowsGone, entry.snapshot_bytes,
                         entry.tokens.size(), impl_->retained_snapshot_bytes,
                         impl_->reserved_snapshot_bytes,
                         impl_->snapshot_capacity_bytes});
      entry.tokens.clear();
      entry.snapshot_bytes = 0;
    }
    const auto release_expired = [&] {
      expired.clear();
      EmitSnapshotEvents(impl_->snapshot_support.on_event, removed);
    };
    // Exact full-prompt hits are safe when a shorter checkpoint remains
    // available for clients that rewrite the assistant's opening tokens, or
    // when this full checkpoint was captured after establishing that boundary
    // (its fallback may now live on disk). Migrate unmarked legacy entries.
    const bool has_fallback =
        stable_prefix_tokens == 0 ||
        std::ranges::any_of(impl_->entries, [&](const auto& entry) {
          return entry->valid && entry->snapshot && impl_->Restorable(*entry) &&
                 (entry->tokens.size() <= stable_prefix_tokens ||
                  (entry->stable_prefix_tokens != 0 &&
                   entry->stable_prefix_tokens <= stable_prefix_tokens)) &&
                 matches_input(entry->input_identity, entry->tokens.size()) &&
                 IsPrefix(entry->tokens, prompt);
        });
    const auto can_reuse = [&](std::size_t count) {
      return has_fallback || count <= stable_prefix_tokens;
    };
    std::size_t source = no_entry;
    std::size_t cached_tokens = 0;
    for (std::size_t index = 0; reuse_prompt && index < impl_->entries.size();
         ++index) {
      const auto& entry = *impl_->entries[index];
      // Evaluated in the original order so the first failing guard is also the
      // reason reported under --log-level=debug.
      std::string_view skip_reason;
      if ((!impl_->snapshot_mode() && !entry.available) || !entry.valid)
        skip_reason = "unavailable";
      else if (!impl_->Restorable(entry))
        skip_reason = "rows_gone";
      else if (!matches_input(entry.input_identity, entry.tokens.size()))
        skip_reason = "input_identity";
      else if (!can_reuse(entry.tokens.size()))
        skip_reason = "stable_prefix_boundary";
      else if (!IsPrefix(entry.tokens, prompt))
        skip_reason = "token_prefix";
      if (!skip_reason.empty()) {
        if (debug_cache) {
          skipped.push_back({index, entry.tokens.size(), skip_reason});
        }
        continue;
      }
      if (source == no_entry || entry.tokens.size() > cached_tokens) {
        source = index;
        cached_tokens = entry.tokens.size();
      }
    }
    // A live final frontier can extend the immutable prompt snapshot. Prefer
    // it on equal prefix lengths too: no restoration or D2H copy is needed.
    std::size_t live_source = no_entry;
    if (reuse_prompt && impl_->snapshot_mode()) {
      for (std::size_t index = 0; index < impl_->entries.size(); ++index) {
        const auto& entry = *impl_->entries[index];
        if (entry.available && !entry.live_tokens.empty() &&
            entry.live_tokens.size() >= cached_tokens &&
            can_reuse(entry.live_tokens.size()) &&
            matches_input(entry.live_identity, entry.live_tokens.size()) &&
            IsPrefix(entry.live_tokens, prompt)) {
          live_source = index;
          cached_tokens = entry.live_tokens.size();
        }
      }
    }

    const bool live_hit = live_source != no_entry;
    const bool cache_hit = live_hit || source != no_entry;
    ContinuationLookup lookup;
    if (!cache_hit) {
      lookup.miss_reason = reuse_prompt ? "no_checkpoint" : "disabled";
      const auto inspect = [&](const auto& tokens, const auto& identity) {
        if (tokens.empty())
          return;
        const auto common =
            static_cast<std::size_t>(std::mismatch(tokens.begin(), tokens.end(),
                                                   prompt.begin(), prompt.end())
                                         .first -
                                     tokens.begin());
        if (lookup.checkpoint_tokens == 0 ||
            common > lookup.common_prefix_tokens) {
          lookup = {matches_input(identity, tokens.size()) ? "prefix_changed"
                                                           : "input_changed",
                    common, tokens.size()};
        }
      };
      if (reuse_prompt) {
        for (const auto& entry : impl_->entries) {
          if (entry->valid)
            inspect(entry->tokens, entry->input_identity);
          inspect(entry->live_tokens, entry->live_identity);
        }
      }
    }
    std::size_t selected = live_hit ? live_source : source;
    bool evicting = false;
    std::size_t evict_index = 0;
    std::size_t evict_tokens = 0;
    std::size_t evict_stable_prefix_tokens = 0;
    if ((impl_->snapshot_mode() && !live_hit) || !cache_hit) {
      const bool bound =
          cache_hit && impl_->entries[source]->snapshot->BoundToState();
      selected =
          bound ? impl_->RowOwner(*impl_->entries[source], true) : no_entry;
      std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
      for (std::size_t index = 0; !bound && index < impl_->state_count;
           ++index) {
        const auto& entry = *impl_->entries[index];
        // Borrowed rows save the restore a copy, never another
        // conversation's live frontier, whose loss costs its whole prefill.
        // A prompt inside the frontier retries that conversation and
        // replaces the reply the frontier holds.
        if (entry.available &&
            (entry.live_tokens.empty() ||
             IsPrefix(prompt, entry.live_tokens)) &&
            cache_hit && impl_->entries[source]->snapshot &&
            impl_->entries[source]->snapshot->PrefersState(*entry.state)) {
          selected = index;
          break;
        }
        if (entry.available && entry.state_last_used < oldest) {
          selected = index;
          oldest = entry.state_last_used;
        }
      }
      if (debug_cache && selected != no_entry &&
          impl_->entries[selected]->valid) {
        const auto& slot = *impl_->entries[selected];
        evicting = true;
        evict_index = selected;
        evict_tokens = slot.tokens.size();
        evict_stable_prefix_tokens = slot.stable_prefix_tokens;
      }
    }

    if (selected != no_entry) {
      auto& entry = *impl_->entries[selected];
      entry.available = false;
      const bool needs_invalidation = entry.dirty && !cache_hit;
      entry.dirty = true;
      entry.state_last_used = ++impl_->clock;
      entry.live_tokens.clear();
      entry.live_identity.clear();

      std::shared_ptr<const ContinuationSnapshot> snapshot;
      if (impl_->snapshot_mode()) {
        if (cache_hit && !live_hit) {
          auto& source_entry = *impl_->entries[source];
          snapshot = source_entry.snapshot;
          source_entry.snapshot_last_used = ++impl_->clock;
          if (impl_->RestoreDiverges(source, prompt))
            source_entry.purpose = SnapshotPurpose::kBranchPoint;
        }
      } else {
        entry.valid = false;
        entry.tokens.clear();
      }
      lock.unlock();
      release_expired();

      std::size_t restored_snapshot_bytes = 0;
      double restore_ms = 0.0;
      try {
        // Still outside the mutex, but inside the guard: these lines allocate,
        // and a failure here must restore `entry.available` rather than leak
        // the slot every other request waits on.
        if (debug_cache) {
          emit_candidate_skips(skipped);
          if (evicting) {
            Logger::Debug(
                "cache",
                "event=capture_evicts index=" + std::to_string(evict_index) +
                    " tokens=" + std::to_string(evict_tokens) +
                    " stable_prefix_tokens=" +
                    std::to_string(evict_stable_prefix_tokens) +
                    " prompt_tokens=" + std::to_string(prompt.size()));
          }
        }

        if (needs_invalidation)
          entry.state->Invalidate();
        if (prepare_state)
          prepare_state(*entry.state);
        if (cache_hit && impl_->snapshot_mode() && !live_hit) {
          if (snapshot == nullptr) {
            throw std::runtime_error(
                "continuation cache snapshot entry is empty");
          }
          restored_snapshot_bytes = snapshot->PayloadBytes();
          const auto restore_start = std::chrono::steady_clock::now();
          impl_->snapshot_support.restore(*entry.state, *snapshot);
          // Restoration replaces the saved RoPE layout. Reattach this
          // request's suffix (which may add images after the checkpoint).
          if (prepare_state && !input_prefixes.empty())
            prepare_state(*entry.state);
          restore_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - restore_start)
                           .count();
        }
      } catch (...) {
        entry.state->Invalidate();
        {
          const std::lock_guard<std::mutex> failure_lock(impl_->mutex);
          entry.available = true;
          entry.dirty = false;
          entry.state_last_used = ++impl_->clock;
        }
        impl_->condition.notify_one();
        throw;
      }
      Lease lease(this, selected, cache_hit, cached_tokens, source,
                  restored_snapshot_bytes, restore_ms);
      lease.input_identity_.assign(input_identity.begin(),
                                   input_identity.end());
      lease.input_prefixes_.assign(input_prefixes.begin(),
                                   input_prefixes.end());
      lease.prompt_tokens_ = prompt.size();
      lease.stable_prefix_tokens_ = stable_prefix_tokens;
      lease.lookup_ = lookup;
      return lease;
    }

    lock.unlock();
    release_expired();
    if (is_cancelled && is_cancelled()) {
      return {};
    }
    // No slot could be captured, so this scan's records are the only answer
    // to "why was my checkpoint not reused?" — exactly the question contention
    // raises. Emit them here instead of dropping them for the next poll;
    // nothing is reserved yet, so a failure while formatting simply unwinds
    // out of Acquire.
    if (debug_cache && !wait_reported && !skipped.empty()) {
      emit_candidate_skips(skipped);
      wait_reported = true;
    }
    lock.lock();
    impl_->condition.wait_for(lock, kCancellationPollInterval);
  }
}

std::size_t ContinuationCache::CachedPrefixTokens(
    std::span<const ContinuationToken> prompt,
    std::span<const std::uint8_t> input_identity,
    std::span<const ContinuationInputPrefix> input_prefixes) const {
  const auto matches = [&](const auto& tokens, const auto& identity) {
    return IsPrefix(tokens, prompt) &&
           std::ranges::equal(
               identity, PrefixInputIdentity(input_identity, input_prefixes,
                                             tokens.size()));
  };
  // Same candidates as Acquire: retained checkpoints, and live frontiers
  // whose state is not leased.
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  std::size_t longest = 0;
  for (const auto& entry : impl_->entries) {
    if (entry->valid && impl_->Restorable(*entry) &&
        (impl_->snapshot_mode() || entry->available) &&
        entry->tokens.size() > longest &&
        matches(entry->tokens, entry->input_identity))
      longest = entry->tokens.size();
    if (impl_->snapshot_mode() && entry->available &&
        entry->live_tokens.size() > longest &&
        matches(entry->live_tokens, entry->live_identity))
      longest = entry->live_tokens.size();
  }
  return longest;
}

std::size_t ContinuationCache::CommonPrefixTokens(
    std::span<const ContinuationToken> prompt,
    std::span<const std::uint8_t> input_identity,
    std::span<const ContinuationInputPrefix> input_prefixes) const {
  // Records store one identity for their complete token list. Requiring it to
  // match the prompt's identity at that length conservatively skips records
  // whose images differ anywhere, so a boundary never spans an image change.
  const auto common = [&](const auto& tokens, const auto& identity) {
    if (tokens.empty() ||
        !std::ranges::equal(
            identity,
            PrefixInputIdentity(input_identity, input_prefixes, tokens.size())))
      return std::size_t{0};
    return static_cast<std::size_t>(std::ranges::mismatch(tokens, prompt).in1 -
                                    tokens.begin());
  };
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  std::size_t longest = 0;
  for (const auto& entry : impl_->entries) {
    if (entry->valid && impl_->Restorable(*entry))
      longest = std::max(longest, common(entry->tokens, entry->input_identity));
    longest =
        std::max(longest, common(entry->live_tokens, entry->live_identity));
  }
  return longest;
}

std::size_t ContinuationCache::capacity() const noexcept {
  return impl_->state_count;
}

std::size_t ContinuationCache::entry_capacity() const noexcept {
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->snapshot_mode() ? impl_->entries.size() - impl_->state_count
                                : impl_->entries.size();
}

std::size_t ContinuationCache::snapshot_capacity_bytes() const noexcept {
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->snapshot_capacity_bytes;
}

std::size_t ContinuationCache::retained_snapshot_bytes() const noexcept {
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->retained_snapshot_bytes;
}

std::size_t ContinuationCache::reserved_snapshot_bytes() const noexcept {
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->reserved_snapshot_bytes;
}

ContinuationState& ContinuationCache::StateAt(std::size_t index) {
  return *impl_->entries.at(index)->state;
}

void ContinuationCache::ShrinkSnapshotsToRoom(
    std::optional<std::int64_t> room,
    std::span<const ContinuationToken> incoming,
    std::span<const std::uint8_t> incoming_identity, std::size_t source_index,
    bool preserve_source, bool acquire_ranking,
    std::span<const ContinuationInputPrefix> input_prefixes,
    std::size_t stable_prefix_tokens) {
  if (!room.has_value() || !impl_->snapshot_mode())
    return;
  std::vector<std::shared_ptr<const ContinuationSnapshot>> freed;
  std::vector<SnapshotEvent> events;
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    const std::size_t target = ClampRoomSum(
        impl_->retained_snapshot_bytes + impl_->reserved_snapshot_bytes, *room);
    // The lookup's own restore predicate, so the Acquire shrink protects
    // exactly what the lookup could restore. has_fallback is read before
    // any eviction, a superset of the lookup's (eviction only removes
    // fallbacks): protection errs towards keeping, never towards evicting
    // a restore source. Skipped on the reserve path.
    const auto matches_input = [&](const auto& identity, std::size_t count) {
      return std::ranges::equal(
          identity,
          PrefixInputIdentity(incoming_identity, input_prefixes, count));
    };
    const bool has_fallback =
        !acquire_ranking || stable_prefix_tokens == 0 ||
        std::ranges::any_of(impl_->entries, [&](const auto& entry) {
          return entry->valid && entry->snapshot && impl_->Restorable(*entry) &&
                 (entry->tokens.size() <= stable_prefix_tokens ||
                  (entry->stable_prefix_tokens != 0 &&
                   entry->stable_prefix_tokens <= stable_prefix_tokens)) &&
                 matches_input(entry->input_identity, entry->tokens.size()) &&
                 IsPrefix(entry->tokens, incoming);
        });
    const auto can_reuse = [&](std::size_t count) {
      return has_fallback || count <= stable_prefix_tokens;
    };
    // Within the winning class the oldest copy that reclaims a quarter of
    // what the loop still needs goes first: a copy whose removal only lets
    // go of handles another entry still holds frees almost nothing, and the
    // next round would then remove a whole family. Without a qualifying
    // copy the oldest copy of the class goes, as before.
    const auto oldest = [&](bool allow_source) {
      const std::size_t no_entry = impl_->entries.size();
      const std::size_t needed = impl_->retained_snapshot_bytes +
                                 impl_->reserved_snapshot_bytes - target;
      std::size_t selected = no_entry;
      std::size_t qualified = no_entry;
      int selected_prefix = 0;
      std::size_t selected_key = 0;
      std::uint64_t selected_age = 0;
      std::uint64_t qualified_age = 0;
      bool have_candidate = false;
      for (std::size_t i = impl_->state_count; i < impl_->entries.size(); ++i) {
        const auto& entry = *impl_->entries[i];
        if (!entry.valid || entry.snapshot == nullptr ||
            (!allow_source && i == source_index))
          continue;
        // At Acquire the request's restorable copies go last (a prefix of
        // the incoming prompt ranks redundant at a reserve, first to go, which
        // is backwards here), longest prefix last of all; the rest keep
        // main's removal order without an incoming prompt.
        int prefix = 0;
        std::size_t key = 0;
        if (acquire_ranking && impl_->Restorable(entry) &&
            entry.tokens.size() <= incoming.size() &&
            matches_input(entry.input_identity, entry.tokens.size()) &&
            can_reuse(entry.tokens.size()) &&
            IsPrefix(entry.tokens, incoming)) {
          prefix = 1;
          key = entry.tokens.size();
        } else if (acquire_ranking) {
          key = static_cast<std::size_t>(impl_->RemovalPriority(i));
        } else {
          key = static_cast<std::size_t>(
              impl_->RemovalPriority(i, incoming, incoming_identity));
        }
        const std::uint64_t age = entry.snapshot_last_used;
        if (!have_candidate || prefix < selected_prefix ||
            (prefix == selected_prefix && key < selected_key)) {
          selected = i;
          selected_prefix = prefix;
          selected_key = key;
          selected_age = age;
          qualified = no_entry;
          qualified_age = 0;
          have_candidate = true;
        } else if (prefix != selected_prefix || key != selected_key) {
          continue;
        }
        if (age < selected_age) {
          selected = i;
          selected_age = age;
        }
        if (impl_->Reclaimable(entry) * 4 >= needed &&
            (qualified == no_entry || age < qualified_age)) {
          qualified = i;
          qualified_age = age;
        }
      }
      return qualified != no_entry ? qualified : selected;
    };
    while (impl_->retained_snapshot_bytes + impl_->reserved_snapshot_bytes >
           target) {
      std::size_t victim = oldest(false);
      if (victim == impl_->entries.size() && !preserve_source)
        victim = oldest(true);
      if (victim == impl_->entries.size())
        break;
      auto& entry = *impl_->entries[victim];
      freed.push_back(impl_->TakeSnapshot(entry));
      const std::size_t bytes = entry.snapshot_bytes;
      const std::size_t tokens = entry.tokens.size();
      entry.tokens.clear();
      entry.snapshot_bytes = 0;
      entry.valid = false;
      impl_->Discharge(entry);
      events.push_back(SnapshotEvent{
          .action = SnapshotEventAction::kRemoved,
          .reason = SnapshotEventReason::kHostFloor,
          .snapshot_bytes = bytes,
          .token_count = tokens,
          .retained_snapshot_bytes = impl_->retained_snapshot_bytes,
          .reserved_snapshot_bytes = impl_->reserved_snapshot_bytes,
          .capacity_bytes = impl_->snapshot_capacity_bytes,
      });
    }
  }
  freed.clear();
  EmitSnapshotEvents(impl_->snapshot_support.on_event, events);
}

bool ContinuationCache::ReserveSnapshot(
    std::size_t source_index, std::size_t snapshot_bytes,
    std::size_t token_count, bool preserve_source, SnapshotPurpose& purpose,
    std::span<const ContinuationToken> replacement_prefix,
    std::span<const std::uint8_t> input_identity, bool bound) {
  std::vector<std::shared_ptr<const ContinuationSnapshot>> removed_snapshots;
  std::vector<SnapshotEvent> events;
  bool admitted = false;
  const int max_priority = MaxRemovalPriority(purpose);
  const auto incoming = IsContinuation(purpose)
                            ? replacement_prefix
                            : std::span<const ContinuationToken>{};
  const auto removable =
      impl_->RemovableFor(bound, incoming, input_identity, token_count);
  const auto priority_for = [&](std::size_t candidate) {
    return impl_->RemovalPriority(candidate, incoming, input_identity);
  };
  // Snapshot retained BEFORE the shrink: the fit bound must credit the bytes
  // the shrink frees, or the deficit is charged twice and the reserve refuses
  // swaps the floor rule allows.
  const std::size_t preshrink_retained = retained_snapshot_bytes();
  const std::optional<std::int64_t> room =
      ReadSnapshotRoom(impl_->snapshot_support, preshrink_retained);
  // A light reservation must prove it can fit before any removal, even
  // under host pressure. Its fit cap below already includes the floor.
  if (!bound)
    ShrinkSnapshotsToRoom(room, incoming, input_identity, source_index,
                          preserve_source, /*acquire_ranking=*/false);
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    // Outstanding reservations consume room: a second session cannot be
    // admitted against room the first already claimed.
    const std::size_t fit_cap =
        room.has_value() ? std::min(impl_->snapshot_capacity_bytes,
                                    ClampRoomSum(preshrink_retained, *room))
                         : impl_->snapshot_capacity_bytes;
    const bool floor_binds = fit_cap < impl_->snapshot_capacity_bytes;
    const SnapshotEventReason pressure_reason =
        floor_binds ? SnapshotEventReason::kHostFloor
                    : SnapshotEventReason::kByteCapacity;
    const auto make_event = [&](SnapshotEventAction action,
                                SnapshotEventReason reason, std::size_t bytes,
                                std::size_t tokens) {
      return SnapshotEvent{
          .action = action,
          .reason = reason,
          .snapshot_bytes = bytes,
          .token_count = tokens,
          .retained_snapshot_bytes = impl_->retained_snapshot_bytes,
          .reserved_snapshot_bytes = impl_->reserved_snapshot_bytes,
          .capacity_bytes = impl_->snapshot_capacity_bytes,
      };
    };
    const auto fits = [&] {
      const std::size_t used = impl_->retained_snapshot_bytes +
                               impl_->reserved_snapshot_bytes +
                               impl_->HeldBytes();
      return snapshot_bytes != 0 && used <= fit_cap &&
             snapshot_bytes <= fit_cap - used;
    };
    if (!IsContinuation(purpose) &&
        std::ranges::none_of(impl_->entries.begin() + impl_->state_count,
                             impl_->entries.end(),
                             [](const auto& entry) { return !entry->valid; }) &&
        [&] {
          for (std::size_t i = impl_->state_count; i < impl_->entries.size();
               ++i)
            if (i != source_index && removable(i) &&
                priority_for(i) <= max_priority)
              return false;
          return true;
        }()) {
      events.push_back(make_event(SnapshotEventAction::kSkipped,
                                  SnapshotEventReason::kEntryCapacity,
                                  snapshot_bytes, token_count));
    } else {
      // The same quarter rule as the shrink: within the best rank, the
      // oldest copy whose removal frees a quarter of what the fit still
      // needs goes first, so a copy holding only shared pieces does not
      // make the loop remove a whole family. Without one, the oldest copy
      // of the rank goes, as before.
      const auto oldest_snapshot = [&](bool allow_source) {
        const std::size_t no_entry = impl_->entries.size();
        const std::size_t used = impl_->retained_snapshot_bytes +
                                 impl_->reserved_snapshot_bytes +
                                 impl_->HeldBytes();
        const std::size_t needed = used + snapshot_bytes > fit_cap
                                       ? used + snapshot_bytes - fit_cap
                                       : 0;
        std::size_t selected = no_entry;
        std::size_t qualified = no_entry;
        std::uint64_t oldest = 0;
        std::uint64_t qualified_age = 0;
        int priority = 4;
        for (std::size_t candidate = impl_->state_count;
             candidate < impl_->entries.size(); ++candidate) {
          const auto& entry = *impl_->entries[candidate];
          if (!entry.valid || entry.snapshot == nullptr ||
              !removable(candidate) || !impl_->RemovalFreesMemory(entry) ||
              (!allow_source && candidate == source_index)) {
            continue;
          }
          const int rank = priority_for(candidate);
          if (rank > max_priority)
            continue;
          const std::uint64_t age = entry.snapshot_last_used;
          if (rank < priority) {
            selected = candidate;
            priority = rank;
            oldest = age;
            qualified = no_entry;
            qualified_age = 0;
          } else if (rank != priority) {
            continue;
          }
          if (age < oldest) {
            selected = candidate;
            oldest = age;
          }
          if (impl_->Reclaimable(entry) * 4 >= needed &&
              (qualified == no_entry || age < qualified_age)) {
            qualified = candidate;
            qualified_age = age;
          }
        }
        return qualified != no_entry ? qualified : selected;
      };

      const auto can_replace_source = [&] {
        if (preserve_source || !IsContinuation(purpose) ||
            source_index >= impl_->entries.size() || replacement_prefix.empty())
          return false;
        const auto& source = *impl_->entries[source_index];
        return source.valid && source.snapshot && removable(source_index) &&
               impl_->RemovalFreesMemory(source) &&
               priority_for(source_index) < 3 &&
               source.tokens.size() < replacement_prefix.size() &&
               std::ranges::equal(source.input_identity, input_identity) &&
               IsPrefix(source.tokens, replacement_prefix);
      };

      // Publishing a retained prefix again replaces that copy, so reclaim it
      // before another family's and keep a learned branch point learned.
      std::size_t exact = impl_->entries.size();
      if (replacement_prefix.size() == token_count) {
        for (std::size_t candidate = impl_->state_count;
             candidate < impl_->entries.size(); ++candidate) {
          const auto& entry = *impl_->entries[candidate];
          if (candidate != source_index && entry.valid && entry.snapshot &&
              removable(candidate) && impl_->RemovalFreesMemory(entry) &&
              std::ranges::equal(entry.tokens, replacement_prefix) &&
              std::ranges::equal(entry.input_identity, input_identity)) {
            exact = candidate;
            break;
          }
        }
      }

      std::size_t fixed_bytes =
          impl_->reserved_snapshot_bytes + impl_->HeldBytes();
      if (bound && !fits()) {
        std::size_t reclaimable = 0;
        for (std::size_t i = impl_->state_count; i < impl_->entries.size();
             ++i) {
          const auto& entry = *impl_->entries[i];
          if (entry.valid && entry.snapshot &&
              !(preserve_source && i == source_index) && removable(i) &&
              impl_->RemovalFreesMemory(entry) &&
              priority_for(i) <= max_priority)
            reclaimable += impl_->Reclaimable(entry);
        }
        fixed_bytes += impl_->retained_snapshot_bytes - reclaimable;
      }
      const bool can_fit_after_eviction =
          snapshot_bytes != 0 && fixed_bytes <= fit_cap &&
          snapshot_bytes <= fit_cap - fixed_bytes;
      const auto remove = [&](std::size_t target, SnapshotEventReason reason) {
        auto& entry = *impl_->entries[target];
        const std::size_t removed_bytes = entry.snapshot_bytes;
        const std::size_t removed_tokens = entry.tokens.size();
        removed_snapshots.push_back(impl_->TakeSnapshot(entry));
        entry.tokens.clear();
        entry.snapshot_bytes = 0;
        entry.valid = false;
        impl_->Discharge(entry);
        events.push_back(make_event(SnapshotEventAction::kRemoved, reason,
                                    removed_bytes, removed_tokens));
      };
      while (can_fit_after_eviction && !fits()) {
        if (exact < impl_->entries.size() && impl_->entries[exact]->valid) {
          if (impl_->entries[exact]->purpose == SnapshotPurpose::kBranchPoint)
            purpose = SnapshotPurpose::kBranchPoint;
          remove(exact, SnapshotEventReason::kExactReplacement);
          continue;
        }
        std::size_t target = oldest_snapshot(false);
        // Advance this family before sacrificing another family's last copy,
        // unless the source is a branch point other prompts still diverge at.
        // Verify the source: another lease may have replaced its record.
        if (can_replace_source() &&
            (target == impl_->entries.size() || priority_for(target) == 3))
          target = source_index;
        if (target == impl_->entries.size() && !preserve_source) {
          target = oldest_snapshot(true);
        }
        if (target == impl_->entries.size()) {
          break;
        }
        remove(target, pressure_reason);
      }

      if (fits()) {
        impl_->reserved_snapshot_bytes += snapshot_bytes;
        admitted = true;
      } else {
        events.push_back(make_event(SnapshotEventAction::kSkipped,
                                    pressure_reason, snapshot_bytes,
                                    token_count));
      }
    }
  }
  removed_snapshots.clear();
  EmitSnapshotEvents(impl_->snapshot_support.on_event, events);
  return admitted;
}

void ContinuationCache::SkipSnapshot(std::size_t reservation_bytes,
                                     SnapshotEventReason reason,
                                     std::size_t snapshot_bytes,
                                     std::size_t token_count) noexcept {
  SnapshotEvent event;
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    if (reservation_bytes <= impl_->reserved_snapshot_bytes) {
      impl_->reserved_snapshot_bytes -= reservation_bytes;
    } else {
      impl_->reserved_snapshot_bytes = 0;
    }
    event = {
        .action = SnapshotEventAction::kSkipped,
        .reason = reason,
        .snapshot_bytes = snapshot_bytes,
        .token_count = token_count,
        .retained_snapshot_bytes = impl_->retained_snapshot_bytes,
        .reserved_snapshot_bytes = impl_->reserved_snapshot_bytes,
        .capacity_bytes = impl_->snapshot_capacity_bytes,
    };
  }
  EmitSnapshotEvents(impl_->snapshot_support.on_event,
                     std::span<const SnapshotEvent>(&event, 1));
}

std::size_t ContinuationCache::Commit(
    std::size_t index, std::size_t source_index, std::size_t reservation_bytes,
    std::vector<ContinuationToken> tokens,
    std::shared_ptr<const ContinuationSnapshot> snapshot,
    std::vector<std::uint8_t> input_identity,
    std::vector<ContinuationToken> live_tokens,
    std::vector<std::uint8_t> live_identity, bool release_state,
    std::size_t* published_index, std::size_t stable_prefix_tokens,
    SnapshotPurpose purpose) {
  const std::size_t token_count = tokens.size();
  const int max_priority = MaxRemovalPriority(purpose);
  const auto incoming = IsContinuation(purpose)
                            ? std::span<const ContinuationToken>(tokens)
                            : std::span<const ContinuationToken>{};
  const auto priority_for = [&](std::size_t candidate) {
    return impl_->RemovalPriority(candidate, incoming, input_identity);
  };
  const std::size_t snapshot_bytes =
      snapshot != nullptr ? snapshot->PayloadBytes() : 0;
  SnapshotEventReason skip_reason = SnapshotEventReason::kCaptureFailure;
  bool retain_snapshot = impl_->snapshot_mode() && snapshot != nullptr &&
                         !tokens.empty() && reservation_bytes != 0 &&
                         snapshot_bytes != 0 &&
                         snapshot_bytes == reservation_bytes;
  if (snapshot != nullptr &&
      (reservation_bytes == 0 || snapshot_bytes == 0 ||
       snapshot_bytes != reservation_bytes || tokens.empty())) {
    skip_reason = SnapshotEventReason::kReservationMismatch;
  }

  std::shared_ptr<const ContinuationSnapshot> retained_snapshot;
  if (retain_snapshot) {
    retained_snapshot = std::move(snapshot);
  }

  // Shared pieces are read outside the mutex: the snapshot is immutable, so
  // naming its pieces does not block another request. A sum past the
  // snapshot's size or an id given twice means no sharing at all.
  std::vector<ContinuationSnapshot::SharedPiece> shared_pieces;
  std::size_t shared_own_bytes = snapshot_bytes;
  if (retained_snapshot != nullptr) {
    try {
      retained_snapshot->AppendSharedPieces(shared_pieces);
    } catch (...) {
      // Counted whole then: the reservation below must be given back.
      shared_pieces.clear();
    }
    std::size_t shared_sum = 0;
    bool shared_ok = true;
    for (std::size_t i = 0; shared_ok && i < shared_pieces.size(); ++i) {
      for (std::size_t j = 0; j < i; ++j) {
        if (shared_pieces[j].id == shared_pieces[i].id)
          shared_ok = false;
      }
      if (shared_pieces[i].id == nullptr ||
          shared_pieces[i].bytes > snapshot_bytes - shared_sum)
        shared_ok = false;
      else
        shared_sum += shared_pieces[i].bytes;
    }
    if (shared_ok)
      shared_own_bytes = snapshot_bytes - shared_sum;
    else
      shared_pieces.clear();
  }

  std::vector<std::shared_ptr<const ContinuationSnapshot>> removed_snapshots;
  std::vector<SnapshotEvent> events;
  std::size_t retained_bytes = 0;
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    if (reservation_bytes <= impl_->reserved_snapshot_bytes) {
      impl_->reserved_snapshot_bytes -= reservation_bytes;
    } else {
      impl_->reserved_snapshot_bytes = 0;
      retain_snapshot = false;
      skip_reason = SnapshotEventReason::kReservationMismatch;
    }

    const auto make_event = [&](SnapshotEventAction action,
                                SnapshotEventReason reason, std::size_t bytes,
                                std::size_t token_count) {
      return SnapshotEvent{
          .action = action,
          .reason = reason,
          .snapshot_bytes = bytes,
          .token_count = token_count,
          .retained_snapshot_bytes = impl_->retained_snapshot_bytes,
          .reserved_snapshot_bytes = impl_->reserved_snapshot_bytes,
          .capacity_bytes = impl_->snapshot_capacity_bytes,
      };
    };

    auto& state_entry = *impl_->entries.at(index);
    if (impl_->snapshot_mode()) {
      if (release_state) {
        state_entry.live_tokens = std::move(live_tokens);
        state_entry.live_identity = std::move(live_identity);
      }
      const bool bound = retain_snapshot && retained_snapshot->BoundToState();
      const auto removable =
          impl_->RemovableFor(bound, incoming, input_identity, token_count);
      if (bound) {
        // A later capture may already have replaced this lineage. A bound
        // copy also cannot replace an identical portable branch.
        retain_snapshot =
            retained_snapshot->PrefersState(*state_entry.state) &&
            std::ranges::none_of(impl_->entries, [&](const auto& peer) {
              return peer->valid && peer->snapshot &&
                     !peer->snapshot->BoundToState() &&
                     peer->tokens == tokens &&
                     peer->input_identity == input_identity;
            });
      }
      if (retain_snapshot) {
        const std::size_t no_entry = impl_->entries.size();
        std::size_t target = no_entry;
        bool exact_replacement = false;
        bool last_copy_eviction = false;
        for (std::size_t candidate = impl_->state_count;
             candidate < impl_->entries.size(); ++candidate) {
          const auto& entry = *impl_->entries[candidate];
          if (entry.valid && entry.tokens == tokens &&
              entry.input_identity == input_identity) {
            target = candidate;
            exact_replacement = true;
            break;
          }
        }
        if (target == no_entry) {
          for (std::size_t candidate = impl_->state_count;
               candidate < impl_->entries.size(); ++candidate) {
            if (!impl_->entries[candidate]->valid) {
              target = candidate;
              break;
            }
          }
        }
        if (target == no_entry && !bound) {
          // An edited branch can replace its old, incompatible tail before
          // evicting checkpoints of the shared prefix. This keeps a new stable
          // boundary and complete prompt within the same bounded entry pool.
          if (source_index < impl_->entries.size()) {
            const auto& source = *impl_->entries[source_index];
            std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
            for (std::size_t candidate = impl_->state_count;
                 candidate < impl_->entries.size(); ++candidate) {
              const auto& entry = *impl_->entries[candidate];
              if (!source.valid || source.snapshot->BoundToState() ||
                  source.tokens.empty() || !IsPrefix(source.tokens, tokens) ||
                  !entry.valid || candidate == source_index ||
                  entry.input_identity != input_identity ||
                  entry.tokens.size() <= source.tokens.size() ||
                  IsPrefix(entry.tokens, tokens) ||
                  !IsPrefix(source.tokens, entry.tokens) ||
                  priority_for(candidate) > max_priority)
                continue;
              if (entry.snapshot_last_used < oldest) {
                target = candidate;
                oldest = entry.snapshot_last_used;
              }
            }
          }
        }
        if (target == no_entry) {
          std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
          int priority = 4;
          for (std::size_t candidate = impl_->state_count;
               candidate < impl_->entries.size(); ++candidate) {
            if (!bound && candidate == source_index &&
                (impl_->entries.size() - impl_->state_count > 1 ||
                 !IsContinuation(purpose))) {
              continue;
            }
            const auto& entry = *impl_->entries[candidate];
            if (!removable(candidate))
              continue;
            const int rank = priority_for(candidate);
            if (rank > max_priority)
              continue;
            if (rank < priority ||
                (rank == priority && entry.snapshot_last_used < oldest)) {
              target = candidate;
              priority = rank;
              oldest = entry.snapshot_last_used;
            }
          }
          last_copy_eviction = priority == 3;
        }
        if (last_copy_eviction && IsContinuation(purpose) &&
            source_index < impl_->entries.size()) {
          const auto& source = *impl_->entries[source_index];
          if (source.valid && removable(source_index) &&
              priority_for(source_index) < 3 &&
              source.input_identity == input_identity &&
              source.tokens.size() < tokens.size() &&
              IsPrefix(source.tokens, tokens))
            target = source_index;
        }
        if (target == no_entry) {
          retain_snapshot = false;
          skip_reason = SnapshotEventReason::kEntryCapacity;
          // Optional copies cannot displace a last useful checkpoint, even
          // when another publication consumed a free record after reservation.
        }
        if (target != no_entry) {
          auto& snapshot_entry = *impl_->entries[target];
          // Republishing the same prefix, as an uncached request for exactly
          // a learned branch point does, keeps the learned divergence.
          const bool learned =
              exact_replacement &&
              snapshot_entry.purpose == SnapshotPurpose::kBranchPoint;
          if (snapshot_entry.snapshot != nullptr) {
            const std::size_t removed_bytes = snapshot_entry.snapshot_bytes;
            const std::size_t removed_tokens = snapshot_entry.tokens.size();
            removed_snapshots.push_back(impl_->TakeSnapshot(snapshot_entry));
            impl_->Discharge(snapshot_entry);
            snapshot_entry.tokens.clear();
            snapshot_entry.snapshot_bytes = 0;
            snapshot_entry.valid = false;
            events.push_back(make_event(
                SnapshotEventAction::kRemoved,
                exact_replacement ? SnapshotEventReason::kExactReplacement
                                  : SnapshotEventReason::kEntryCapacity,
                removed_bytes, removed_tokens));
          }
          // What this snapshot adds: its own bytes plus the pieces the
          // cache does not already hold.
          std::size_t added_bytes = shared_own_bytes;
          for (const auto& piece : shared_pieces) {
            if (impl_->pieces.find(piece.id) == impl_->pieces.end())
              added_bytes += piece.bytes;
          }
          const std::size_t used =
              impl_->retained_snapshot_bytes + impl_->reserved_snapshot_bytes;
          if (used > impl_->snapshot_capacity_bytes ||
              added_bytes > impl_->snapshot_capacity_bytes - used) {
            retain_snapshot = false;
            skip_reason = SnapshotEventReason::kReservationMismatch;
          } else {
            snapshot_entry.tokens = std::move(tokens);
            snapshot_entry.input_identity = std::move(input_identity);
            snapshot_entry.snapshot = std::move(retained_snapshot);
            snapshot_entry.snapshot_bytes = snapshot_bytes;
            snapshot_entry.pieces = std::move(shared_pieces);
            snapshot_entry.own_bytes = shared_own_bytes;
            snapshot_entry.stable_prefix_tokens = stable_prefix_tokens;
            snapshot_entry.purpose =
                learned ? SnapshotPurpose::kBranchPoint : purpose;
            snapshot_entry.valid = !snapshot_entry.tokens.empty();
            snapshot_entry.snapshot_last_used = ++impl_->clock;
            impl_->Charge(snapshot_entry);
            retained_bytes = snapshot_bytes;
            if (published_index)
              *published_index = target;
          }
        }
        if (!retain_snapshot) {
          events.push_back(make_event(SnapshotEventAction::kSkipped,
                                      skip_reason, snapshot_bytes,
                                      token_count));
        }
      } else if (snapshot != nullptr || reservation_bytes != 0) {
        events.push_back(make_event(SnapshotEventAction::kSkipped, skip_reason,
                                    snapshot_bytes, token_count));
      }
    } else {
      state_entry.tokens = std::move(tokens);
      state_entry.input_identity = std::move(input_identity);
      state_entry.valid = !state_entry.tokens.empty();
    }
    if (release_state) {
      state_entry.dirty = true;
      state_entry.available = true;
      state_entry.state_last_used = ++impl_->clock;
    }
  }
  removed_snapshots.clear();
  EmitSnapshotEvents(impl_->snapshot_support.on_event, events);
  impl_->condition.notify_all();
  return retained_bytes;
}

void ContinuationCache::Invalidate(std::size_t index,
                                   std::size_t reservation_bytes) noexcept {
  auto& entry = *impl_->entries[index];
  entry.state->Invalidate();
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    if (reservation_bytes <= impl_->reserved_snapshot_bytes) {
      impl_->reserved_snapshot_bytes -= reservation_bytes;
    } else {
      impl_->reserved_snapshot_bytes = 0;
    }
    if (!impl_->snapshot_mode()) {
      entry.tokens.clear();
      entry.valid = false;
    }
    entry.live_tokens.clear();
    entry.live_identity.clear();
    entry.dirty = false;
    entry.available = true;
    entry.state_last_used = ++impl_->clock;
  }
  impl_->condition.notify_one();
}

}  // namespace superroc::server
