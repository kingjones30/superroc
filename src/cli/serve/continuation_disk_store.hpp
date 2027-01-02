#ifndef SUPERROC_SERVER_CONTINUATION_DISK_STORE_HPP_
#define SUPERROC_SERVER_CONTINUATION_DISK_STORE_HPP_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/cli/serve/text_model_runner.hpp"

namespace superroc::server {

enum class ContinuationDiskEventAction : std::uint8_t {
  kStored,
  kRestored,
  kMiss,
  kRemoved,
  kSkipped,
};

enum class ContinuationDiskEventReason : std::uint8_t {
  kSaved,
  kHit,
  kNotFound,
  kUnsupported,
  kByteCapacity,
  kStagingCapacity,
  kLru,
  kExactReplacement,
  /// A stored prefix already covers this checkpoint within the minimum step.
  kMinStep,
  kCorrupt,
  kChecksumMismatch,
  kUnsafeFile,
  kIoFailure,
  kSerializationFailure,
  kRestoreFailure,
  kBusy,
  /// The entry was written by another engine build: its persistence
  /// identity names a different version + source revision than the binary
  /// that read it. Retained for LRU eviction, never restored.
  kOtherBuild,
  /// The caller holds a shorter prefix, and the read of this one would cost
  /// more time than its tokens save. A read given up halfway names its time.
  kSlower,
};

/// Sanitized disk-cache event. Prompt contents, token values, paths, model
/// identities, and compatibility fingerprints are deliberately absent.
struct ContinuationDiskEvent {
  ContinuationDiskEventAction action{ContinuationDiskEventAction::kMiss};
  ContinuationDiskEventReason reason{ContinuationDiskEventReason::kNotFound};
  std::size_t file_bytes{0};
  std::size_t payload_bytes{0};
  std::size_t token_count{0};
  std::size_t retained_bytes{0};
  std::size_t capacity_bytes{0};
  std::size_t staging_capacity_bytes{0};
  std::size_t staging_used_bytes{0};
  double elapsed_ms{0.0};
  /// kStored: what the save added to the disk, less than file_bytes when
  /// earlier copies hold a part of its rows.
  std::size_t written_bytes{0};
  /// kRestoreFailure: what the runner said.
  std::string detail;
};

struct ContinuationDiskStoreOptions {
  std::filesystem::path directory;
  std::size_t capacity_bytes{TextRunnerDiskCacheOptions::kDefaultCapacityBytes};
  /// Zero resolves to the host snapshot budget, capped by capacity_bytes.
  std::size_t staging_capacity_bytes{0};
  /// Minimum token advance over the longest stored prefix that is still a
  /// prefix of the checkpoint before writing it. Zero disables the gate.
  std::size_t min_checkpoint_step_tokens{0};
  /// Writes the rows that a runner names (PersistentSnapshotRows) once for all
  /// copies that hold them. Copies written so are always read, whatever this
  /// says; an earlier release leaves them alone.
  bool share_rows{false};
};

/// Restart-safe, provider-neutral exact-prefix snapshot store.
///
/// Model code owns compatibility identity and payload serialization. The store
/// owns checksums, exact token verification, byte limits, atomic publication,
/// startup indexing, LRU replacement, permissions, and collision-safe lookup.
///
/// Persistence uses one bounded worker. Payload writes and fsync run outside
/// the metadata gate, so existing entries remain readable during persistence.
class ContinuationDiskStore {
public:
  using EventSink = std::function<void(const ContinuationDiskEvent&)>;
  using KeyHashFunction =
      std::function<std::string(std::span<const std::uint8_t>)>;

  struct SaveResult {
    bool stored{false};
    std::size_t file_bytes{0};
    std::size_t payload_bytes{0};
  };

  struct RestoreResult {
    bool restored{false};
    std::size_t token_count{0};
    std::size_t file_bytes{0};
    std::size_t payload_bytes{0};
    /// The model refused a verified copy halfway: the state is invalid. After
    /// any other miss the state is as it was.
    bool state_lost{false};
    /// The read was given up because it would have ended too late.
    bool given_up{false};
  };

  /// A prefix the state holds already. Only a longer stored one replaces it,
  /// and only within the seconds `seconds` allows for a copy of that many
  /// tokens and file bytes; zero refuses it unread.
  struct HeldPrefix {
    std::size_t token_count{0};
    std::function<double(std::size_t token_count, std::size_t file_bytes)>
        seconds;
  };

  explicit ContinuationDiskStore(ContinuationDiskStoreOptions options,
                                 EventSink event_sink = {},
                                 KeyHashFunction key_hash = {});
  ~ContinuationDiskStore();

  ContinuationDiskStore(const ContinuationDiskStore&) = delete;
  ContinuationDiskStore& operator=(const ContinuationDiskStore&) = delete;
  ContinuationDiskStore(ContinuationDiskStore&&) = delete;
  ContinuationDiskStore& operator=(ContinuationDiskStore&&) = delete;

  /// Exact on-disk size of one stored snapshot file for a compatibility
  /// identity of `identity_bytes` bytes, `token_count` tokens, and
  /// `payload_bytes` of serialized model state, in the store's current format.
  ///
  /// This is the number admission compares against `staging_capacity_bytes`
  /// and `capacity_bytes`. Budgets, defaults, and tests size themselves with
  /// this instead of a hand-computed constant, so the number follows the
  /// format when it changes (the version-2 chunk table added overhead a
  /// version-1 constant missed). Throws std::invalid_argument or
  /// std::overflow_error for inputs outside the format limits.
  [[nodiscard]] static std::size_t FileBytesFor(std::size_t identity_bytes,
                                                std::size_t token_count,
                                                std::size_t payload_bytes);

  [[nodiscard]] SaveResult Save(
      const TextModelRunner& runner,
      std::span<const TextRunnerToken> checkpoint_tokens,
      const TextRunnerSnapshot& snapshot,
      std::span<const std::uint8_t> input_identity = {});

  /// Holds disk-only capture memory against the staging budget until it is
  /// queued or discarded. Reservations can safely outlive the store.
  class CaptureReservation {
  public:
    ~CaptureReservation();
    CaptureReservation(const CaptureReservation&) = delete;
    CaptureReservation& operator=(const CaptureReservation&) = delete;

  private:
    friend class ContinuationDiskStore;
    CaptureReservation(std::shared_ptr<std::atomic<std::size_t>> counter,
                       std::size_t bytes)
        : counter_(std::move(counter)), bytes_(bytes) {}
    std::shared_ptr<std::atomic<std::size_t>> counter_;
    std::size_t bytes_;
  };

  [[nodiscard]] std::unique_ptr<CaptureReservation> ReserveCapture(
      const TextModelRunner& runner, std::size_t token_count,
      std::size_t snapshot_bytes,
      std::span<const std::uint8_t> input_identity = {});

  /// Conservative admission before capturing a snapshot. Includes queued and
  /// active snapshot bytes; failure means a harmless cache skip.
  [[nodiscard]] bool CanSave(
      const TextModelRunner& runner, std::size_t token_count,
      std::size_t snapshot_bytes,
      std::span<const std::uint8_t> input_identity = {}) const;

  /// Enqueues immutable storage, retaining both model and snapshot until done.
  /// The returned byte count is queued work, not completed disk I/O.
  [[nodiscard]] std::size_t SaveAsync(
      std::shared_ptr<const TextModelRunner> runner,
      std::vector<TextRunnerToken> checkpoint_tokens,
      std::shared_ptr<const TextRunnerSnapshot> snapshot,
      std::vector<std::uint8_t> input_identity = {},
      std::unique_ptr<CaptureReservation> reservation = {},
      bool shared_prefix = false);

  /// Drains accepted writes. Shutdown also drains automatically.
  void Flush();

  /// Waits for a copy of this prompt that is still on its way to the disk, when
  /// it is longer than the held prefix and than every stored one. The newest
  /// point of a conversation is often just that: a client that answers at once
  /// would find nothing and read the whole conversation again. `held.seconds`
  /// bounds the wait; a write that is expected to take longer is not waited
  /// for. Returns whether the copy has left the queue.
  bool AwaitQueued(const TextModelRunner& runner,
                   std::span<const TextRunnerToken> prompt,
                   std::span<const std::uint8_t> input_identity,
                   std::span<const ContinuationInputPrefix> input_prefixes,
                   const HeldPrefix& held,
                   const std::function<bool()>& is_cancelled = {});

  /// Restores the longest exact saved prefix of prompt into state. When a
  /// stable boundary is supplied, a later checkpoint requires an earlier
  /// saved prefix too, so legacy full-prompt files cannot bypass migration.
  /// With `held`, a miss leaves the prefix in state usable unless the result
  /// says that the state is lost.
  [[nodiscard]] RestoreResult RestoreLongestPrefix(
      const TextModelRunner& runner, TextRunnerState& state,
      std::span<const TextRunnerToken> prompt,
      std::span<const std::uint8_t> input_identity = {},
      std::size_t stable_prefix_tokens = 0,
      std::span<const ContinuationInputPrefix> input_prefixes = {},
      const HeldPrefix* held = nullptr);

  /// Prefix lengths that prompt shares with stored entries but that no entry
  /// holds exactly.
  ///
  /// For each stored entry of the same compatibility identity, the common
  /// prefix length with prompt is a candidate. Lengths below min_tokens, equal
  /// to prompt.size(), or already stored exactly are dropped. Returns at most
  /// max_boundaries distinct lengths in ascending order. Callers snapshot at
  /// those positions so a prefix shared across conversations (system prompt,
  /// tool schemas) becomes restorable by the next one instead of being
  /// prefilled again.
  [[nodiscard]] std::vector<std::size_t> SharedPrefixBoundaries(
      const TextModelRunner& runner, std::span<const TextRunnerToken> prompt,
      std::size_t min_tokens, std::size_t max_boundaries,
      std::span<const std::uint8_t> input_identity = {},
      std::span<const ContinuationInputPrefix> input_prefixes = {});

  /// Marks the exact entry for tokens as recently used without reading it.
  /// Returns false when no such entry exists.
  [[nodiscard]] bool Touch(const TextModelRunner& runner,
                           std::span<const TextRunnerToken> tokens,
                           std::span<const std::uint8_t> input_identity = {});

  /// True when a stored prefix lies less than min_checkpoint_step_tokens
  /// before tokens, so saving them as a continuation would be skipped. Lets
  /// callers avoid capturing a snapshot only to have it discarded.
  [[nodiscard]] bool WithinCheckpointStep(
      const TextModelRunner& runner, std::span<const TextRunnerToken> tokens,
      std::span<const std::uint8_t> input_identity = {});

  [[nodiscard]] std::size_t entry_count() const noexcept;
  [[nodiscard]] std::size_t retained_bytes() const noexcept;
  [[nodiscard]] std::size_t capacity_bytes() const noexcept;
  [[nodiscard]] std::size_t staging_capacity_bytes() const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_CONTINUATION_DISK_STORE_HPP_
