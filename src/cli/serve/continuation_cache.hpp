#ifndef SUPERROC_SERVER_CONTINUATION_CACHE_HPP_
#define SUPERROC_SERVER_CONTINUATION_CACHE_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace superroc::server {

using ContinuationToken = std::uint32_t;

/// Supplemental input identity for prefixes ending at or before token_count.
/// Ordered boundaries allow a checkpoint before a new image to retain its
/// original identity. The complete request identity applies after the last one.
struct ContinuationInputPrefix {
  std::size_t token_count{0};
  std::vector<std::uint8_t> identity;
};

[[nodiscard]] inline std::span<const std::uint8_t> PrefixInputIdentity(
    std::span<const std::uint8_t> complete,
    std::span<const ContinuationInputPrefix> prefixes, std::size_t count) {
  for (const auto& prefix : prefixes) {
    if (count <= prefix.token_count)
      return prefix.identity;
  }
  return complete;
}

/// Model-private continuation state retained by the common serving cache.
///
/// Implementations own all attention, recurrent, position, and graph-bound
/// state. The cache deliberately cannot inspect or copy those bytes.
class ContinuationState {
public:
  ContinuationState() = default;
  virtual ~ContinuationState() = default;

  ContinuationState(const ContinuationState&) = delete;
  ContinuationState& operator=(const ContinuationState&) = delete;
  ContinuationState(ContinuationState&&) = delete;
  ContinuationState& operator=(ContinuationState&&) = delete;

  /// Discards any partially or fully computed continuation.
  virtual void Invalidate() noexcept = 0;
};

/// Immutable model-private continuation payload.
class ContinuationSnapshot {
public:
  ContinuationSnapshot() = default;
  virtual ~ContinuationSnapshot() = default;

  ContinuationSnapshot(const ContinuationSnapshot&) = delete;
  ContinuationSnapshot& operator=(const ContinuationSnapshot&) = delete;
  ContinuationSnapshot(ContinuationSnapshot&&) = delete;
  ContinuationSnapshot& operator=(ContinuationSnapshot&&) = delete;

  [[nodiscard]] virtual std::size_t PayloadBytes() const noexcept = 0;

  /// One part of PayloadBytes() another snapshot may hold as well.
  struct SharedPiece {
    const void* id{nullptr};
    std::size_t bytes{0};
  };
  /// The parts of PayloadBytes() that other snapshots may hold as well, each
  /// with the address that names it. The cache counts a piece once however
  /// many of its snapshots hold it. The sum never exceeds PayloadBytes().
  virtual void AppendSharedPieces(std::vector<SharedPiece>&) const {}
  /// Bound snapshots require a state that still holds their rows.
  [[nodiscard]] virtual bool BoundToState() const noexcept { return false; }
  /// For portable snapshots this is only a preference. Bound snapshots
  /// must also support checking a busy state's rows during a write.
  [[nodiscard]] virtual bool PrefersState(
      const ContinuationState&) const noexcept {
    return false;
  }
};

enum class SnapshotEventAction : std::uint8_t {
  kRemoved,
  kSkipped,
};

enum class SnapshotEventReason : std::uint8_t {
  kByteCapacity,
  kEntryCapacity,
  kExactReplacement,
  kCaptureFailure,
  kReservationMismatch,
  kHostFloor,
  kRowsGone,
};

/// Continuation boundaries take precedence over optional history/retry copies.
/// A branch point is a continuation boundary learned where two prompts
/// diverged; it stays a branch point after the older prompt's checkpoints go.
enum class SnapshotPurpose : std::uint8_t {
  kContinuation,
  kHistory,
  kRetry,
  kBranchPoint,
};

/// Sanitized snapshot-retention event.
///
/// Token values and prompt contents are deliberately absent.
struct SnapshotEvent {
  SnapshotEventAction action{SnapshotEventAction::kSkipped};
  SnapshotEventReason reason{SnapshotEventReason::kByteCapacity};
  std::size_t snapshot_bytes{0};
  std::size_t token_count{0};
  std::size_t retained_snapshot_bytes{0};
  std::size_t reserved_snapshot_bytes{0};
  std::size_t capacity_bytes{0};
};

/// Explains a miss without exposing prompt or token contents.
struct ContinuationLookup {
  std::string_view miss_reason;
  std::size_t common_prefix_tokens{0};
  std::size_t checkpoint_tokens{0};
};

/// Bounded exact-prefix cache over opaque model continuation states.
///
/// The first deployment uses one entry. Supporting a bounded entry count here
/// keeps cache policy independent from Qwen, DeepSeek, and future providers.
class ContinuationCache {
public:
  using StateFactory = std::function<std::unique_ptr<ContinuationState>()>;
  using CancellationCheck = std::function<bool()>;
  using SnapshotRestore =
      std::function<void(ContinuationState&, const ContinuationSnapshot&)>;
  using SnapshotCapacity = std::function<std::size_t()>;
  using SnapshotEventSink = std::function<void(const SnapshotEvent&)>;
  /// Signed host bytes that snapshots may take on top of the given retained
  /// ones. Nullopt (or an empty callable) keeps main's static-capacity
  /// behaviour exactly.
  using SnapshotRoomBytes =
      std::function<std::optional<std::int64_t>(std::size_t retained_bytes)>;

  struct SnapshotSupport {
    SnapshotRestore restore;
    SnapshotCapacity capacity_bytes;
    SnapshotEventSink on_event;
    SnapshotRoomBytes room_bytes;
    /// The copies lie in memory that nothing else gives back: a removed copy
    /// counts against the capacity until its last user, such as the disk
    /// writer, is done with it.
    bool charge_removed_copies;
  };

  class Lease {
  public:
    Lease() = default;
    ~Lease();

    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    Lease(Lease&& other) noexcept;
    Lease& operator=(Lease&& other) noexcept;

    [[nodiscard]] explicit operator bool() const noexcept {
      return cache_ != nullptr;
    }
    [[nodiscard]] ContinuationState& state() const;
    [[nodiscard]] bool cache_hit() const noexcept { return cache_hit_; }
    [[nodiscard]] std::size_t cached_tokens() const noexcept {
      return cached_tokens_;
    }
    [[nodiscard]] std::size_t restored_snapshot_bytes() const noexcept {
      return restored_snapshot_bytes_;
    }
    [[nodiscard]] double restore_ms() const noexcept { return restore_ms_; }
    [[nodiscard]] bool restored_from_disk() const noexcept {
      return restored_from_disk_;
    }
    [[nodiscard]] ContinuationLookup lookup() const noexcept { return lookup_; }
    [[nodiscard]] bool HasSnapshotFor(
        std::span<const ContinuationToken> tokens) const;

    /// Records a successful restore performed by an optional lower cache tier,
    /// of a longer prefix than the one this lease found in memory.
    void AdoptRestoredPrefix(std::size_t cached_tokens,
                             std::size_t restored_bytes, double restore_ms);

    /// Reserves aggregate retained-snapshot capacity before model allocation.
    ///
    /// Byte-pressure evictions happen synchronously before this returns true.
    /// A verified replacement prefix can retire this family's old boundary
    /// before evicting another family's last copy, unless preserve_source.
    [[nodiscard]] bool TryReserveSnapshot(
        std::size_t snapshot_bytes, std::size_t token_count,
        bool preserve_source = false,
        SnapshotPurpose purpose = SnapshotPurpose::kContinuation,
        std::span<const ContinuationToken> replacement_prefix = {},
        bool bound = false);

    /// Releases an admitted reservation and records a sanitized skip reason.
    void SkipSnapshot(SnapshotEventReason reason, std::size_t snapshot_bytes,
                      std::size_t token_count) noexcept;

    /// Publishes a reserved immutable checkpoint without releasing this state.
    /// Peers can fork it before this lease advances the live continuation.
    /// Intermediate captures preserve the original branching source so later
    /// byte/entry admission cannot replace the required fallback with them.
    std::size_t PublishSnapshot(
        std::vector<ContinuationToken> tokens,
        std::shared_ptr<const ContinuationSnapshot> snapshot,
        bool preserve_source = false);

    /// Atomically publishes the state and the exact tokens it represents.
    ///
    /// Returns the payload bytes actually retained. Snapshot-mode commits may
    /// publish no snapshot when admission or capture failed.
    std::size_t Commit(
        std::vector<ContinuationToken> tokens,
        std::shared_ptr<const ContinuationSnapshot> snapshot = nullptr,
        std::vector<ContinuationToken> live_tokens = {});

    /// Explicitly discards partial state. The destructor does the same if a
    /// lease is not committed.
    void Invalidate() noexcept;

  private:
    friend class ContinuationCache;

    Lease(ContinuationCache* cache, std::size_t index, bool cache_hit,
          std::size_t cached_tokens, std::size_t source_index,
          std::size_t restored_snapshot_bytes, double restore_ms) noexcept;

    ContinuationCache* cache_{nullptr};
    std::size_t index_{0};
    bool cache_hit_{false};
    std::size_t cached_tokens_{0};
    std::size_t source_index_{0};
    std::size_t restored_snapshot_bytes_{0};
    double restore_ms_{0.0};
    bool restored_from_disk_{false};
    std::size_t reserved_snapshot_bytes_{0};
    SnapshotPurpose snapshot_purpose_{SnapshotPurpose::kContinuation};
    std::size_t prompt_tokens_{0};
    std::size_t stable_prefix_tokens_{0};
    std::vector<std::uint8_t> input_identity_;
    std::vector<ContinuationInputPrefix> input_prefixes_;
    [[nodiscard]] std::span<const std::uint8_t> InputIdentity(
        std::size_t count) const {
      return PrefixInputIdentity(input_identity_, input_prefixes_, count);
    }
    ContinuationLookup lookup_;
  };

  /// Snapshot records are separate from execution slots. A zero record count
  /// defaults to capacity; the byte budget bounds retained/in-flight payloads.
  ContinuationCache(std::size_t capacity, const StateFactory& factory,
                    SnapshotSupport snapshot_support = {},
                    std::size_t snapshot_capacity = 0);
  ~ContinuationCache();

  ContinuationCache(const ContinuationCache&) = delete;
  ContinuationCache& operator=(const ContinuationCache&) = delete;
  ContinuationCache(ContinuationCache&&) = delete;
  ContinuationCache& operator=(ContinuationCache&&) = delete;

  /// A nonzero stable prefix requires a fallback at or before that boundary
  /// before a later checkpoint can be reused (including exact retries).
  [[nodiscard]] Lease Acquire(
      std::span<const ContinuationToken> prompt,
      const CancellationCheck& is_cancelled = {},
      std::span<const std::uint8_t> input_identity = {},
      const std::function<void(ContinuationState&)>& prepare_state = {},
      bool reuse_prompt = true, std::size_t stable_prefix_tokens = 0,
      std::span<const ContinuationInputPrefix> input_prefixes = {});

  /// Longest retained prefix of prompt with a matching input identity,
  /// ignoring stable-prefix fallback rules. Leases nothing.
  [[nodiscard]] std::size_t CachedPrefixTokens(
      std::span<const ContinuationToken> prompt,
      std::span<const std::uint8_t> input_identity = {},
      std::span<const ContinuationInputPrefix> input_prefixes = {}) const;

  /// Longest prefix prompt shares with any retained checkpoint or live
  /// frontier of the same input identity, whether or not that record ends
  /// there. This is where prompts diverge, so a checkpoint captured there
  /// serves later prompts that share it. Leases nothing.
  [[nodiscard]] std::size_t CommonPrefixTokens(
      std::span<const ContinuationToken> prompt,
      std::span<const std::uint8_t> input_identity = {},
      std::span<const ContinuationInputPrefix> input_prefixes = {}) const;

  [[nodiscard]] std::size_t capacity() const noexcept;
  /// Immutable checkpoint records, independent of execution capacity().
  [[nodiscard]] std::size_t entry_capacity() const noexcept;
  [[nodiscard]] std::size_t snapshot_capacity_bytes() const noexcept;
  [[nodiscard]] std::size_t retained_snapshot_bytes() const noexcept;
  [[nodiscard]] std::size_t reserved_snapshot_bytes() const noexcept;

private:
  struct Entry;

  [[nodiscard]] ContinuationState& StateAt(std::size_t index);
  /// Reclaiming a retained copy of the same prefix keeps its learned branch
  /// point: purpose becomes kBranchPoint for the publication.
  [[nodiscard]] bool ReserveSnapshot(
      std::size_t source_index, std::size_t snapshot_bytes,
      std::size_t token_count, bool preserve_source, SnapshotPurpose& purpose,
      std::span<const ContinuationToken> replacement_prefix,
      std::span<const std::uint8_t> input_identity, bool bound = false);
  /// Evicts oldest-first until retained+reserved fits used+room (no-op when
  /// room is nullopt). Never evicts source_index when preserve_source. At a
  /// reserve the incoming prompt's own older copies rank redundant (main's
  /// order); at Acquire that order is backwards, so acquire_ranking puts the
  /// copies the lookup could restore from last, longest last, and ranks
  /// everything else in main's order without an incoming prompt. The Acquire
  /// predicate is the lookup's own: the entry's identity must match the
  /// input identity at the entry's length (a checkpoint saved before an
  /// image keeps that boundary's identity), the entry must be a token
  /// prefix of the prompt, and it must pass the stable-prefix rule. At
  /// Acquire incoming_identity is the COMPLETE identity and input_prefixes
  /// resolves it per entry; at a reserve they are main's removal arguments.
  void ShrinkSnapshotsToRoom(
      std::optional<std::int64_t> room,
      std::span<const ContinuationToken> incoming,
      std::span<const std::uint8_t> incoming_identity, std::size_t source_index,
      bool preserve_source, bool acquire_ranking,
      std::span<const ContinuationInputPrefix> input_prefixes = {},
      std::size_t stable_prefix_tokens = 0);
  void SkipSnapshot(std::size_t reservation_bytes, SnapshotEventReason reason,
                    std::size_t snapshot_bytes,
                    std::size_t token_count) noexcept;
  [[nodiscard]] std::size_t Commit(
      std::size_t index, std::size_t source_index,
      std::size_t reservation_bytes, std::vector<ContinuationToken> tokens,
      std::shared_ptr<const ContinuationSnapshot> snapshot,
      std::vector<std::uint8_t> input_identity,
      std::vector<ContinuationToken> live_tokens,
      std::vector<std::uint8_t> live_identity, bool release_state = true,
      std::size_t* published_index = nullptr,
      std::size_t stable_prefix_tokens = 0,
      SnapshotPurpose purpose = SnapshotPurpose::kContinuation);
  void Invalidate(std::size_t index, std::size_t reservation_bytes) noexcept;

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_CONTINUATION_CACHE_HPP_
