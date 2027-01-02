#ifndef SUPERROC_SERVER_COMPONENT_TEXT_CACHE_HPP_
#define SUPERROC_SERVER_COMPONENT_TEXT_CACHE_HPP_

#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>

#include "src/cache/checkpoint.hpp"
#include "src/cache/streaming.hpp"
#include "src/cli/serve/component_cache_metrics.hpp"
#include "src/cli/serve/continuation_cache.hpp"
#include "src/cli/serve/text_publication_wait.hpp"

namespace superroc::server {
class TextModelRunner;
class TextRunnerState;
class TextRunnerSnapshot;
struct TextRunnerDiskCacheOptions;
struct TextPromptContext;

// Only a provider that has not committed any backing may signal this.
// Session state still requires its ledger and an admitted metadata budget.
struct ComponentBackingTooSmall final : std::invalid_argument {
  ComponentBackingTooSmall()
      : std::invalid_argument("insufficient component backing budget") {}
};

// Model-independent serving orchestration; the model supplies physical storage
// and binds its ordinary execution facade to adapter-owned slots.
struct ComponentCaptureBuffer {
  std::span<std::byte> bytes;
  std::function<cache::Payload()> finish;
  // Identity of one underlying allocation, for joining adjacent byte spans.
  // Null providers always transfer each buffer separately.
  const void* allocation{};
  // Consume assigned backing without copying completed append rows. The
  // source view is backend-native and kept immutable by the slot guard.
  std::function<cache::Payload(cache::SlotLease&, std::span<const std::byte>)>
      borrow;
};
struct ComponentCacheResources {
  std::shared_ptr<void> owner;
  std::unique_ptr<cache::Adapter> adapter;
  cache::StreamLease stream;
  std::function<ComponentCaptureBuffer(const cache::PayloadRequest&)> allocate;
  cache::StagingAllocator staging;
  // Prepare on-demand backing immediately before the next prefill chunk.
  std::function<void(std::size_t)> prepare_prefill;
  // Optional capacity bound before assigning a complete capture. False takes
  // the ordinary reclamation path; true still requires every allocation.
  std::function<bool(std::span<const cache::PayloadRequest>)> can_capture;
  // Optional: all payload bytes the backing can ever hold. A capture that
  // could not fit even with every reclaimable prompt gone then evicts none.
  std::function<std::size_t()> payload_capacity;
  // Optional initialization step after slots allocate. The provider leaves
  // payload backing uncommitted until serving selects the post-slot budget.
  std::function<void(std::size_t)> commit_backing;
  cache::PersistenceSource::CopyRows copy_observed_rows;
  // At most this many transfers of one capture/restore are in flight before
  // waiting (16 at most). When the shared pool is momentarily exhausted, the
  // batch settles its own leases and retries. One keeps generic providers
  // usable without a pool-capacity contract.
  std::size_t transfer_batch_size{1};
};

class ComponentTextCache {
public:
  struct Impl;
  class Lease {
  public:
    struct Impl;
    explicit Lease(std::unique_ptr<Impl>);
    ~Lease();
    Lease(const Lease&) = delete;
    [[nodiscard]] ContinuationState& state() const;
    [[nodiscard]] bool cache_hit() const noexcept;
    [[nodiscard]] std::size_t cached_tokens() const noexcept;
    [[nodiscard]] std::size_t restored_snapshot_bytes() const noexcept;
    [[nodiscard]] double restore_ms() const noexcept;
    [[nodiscard]] bool restored_from_disk() const noexcept;
    [[nodiscard]] ContinuationLookup lookup() const noexcept;
    [[nodiscard]] bool HasSnapshotFor(std::span<const ContinuationToken>) const;
    [[nodiscard]] bool TryReserveSnapshot(std::size_t, std::size_t, bool,
                                          SnapshotPurpose,
                                          std::span<const ContinuationToken>,
                                          bool bound = false);
    /// Dual in-pass captures: a second reservation
    /// for the earlier P boundary. Refusing it never disturbs the stable
    /// slot-0 reservation.
    [[nodiscard]] bool TryReserveSecondSnapshot(
        std::size_t, std::size_t, SnapshotPurpose,
        std::span<const ContinuationToken>);
    [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> CaptureSecond();
    std::size_t PublishSecondSnapshot(
        std::vector<ContinuationToken>,
        std::shared_ptr<const ContinuationSnapshot>, bool);
    /// Grid in-pass captures: the views of one pass reserve, capture and
    /// publish one at a time, each while its view is readable. They never
    /// disturb the stable or the P reservation of the same pass.
    [[nodiscard]] bool TryReserveGridSnapshot(
        std::size_t, std::size_t, SnapshotPurpose,
        std::span<const ContinuationToken>);
    [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> CaptureGrid();
    std::size_t PublishGridSnapshot(
        std::vector<ContinuationToken>,
        std::shared_ptr<const ContinuationSnapshot>);
    void SkipSnapshot(SnapshotEventReason, std::size_t, std::size_t) noexcept;
    std::size_t PublishSnapshot(std::vector<ContinuationToken>,
                                std::shared_ptr<const ContinuationSnapshot>,
                                bool);
    std::size_t Commit(std::vector<ContinuationToken>,
                       std::shared_ptr<const ContinuationSnapshot>,
                       std::vector<ContinuationToken>);
    void Invalidate() noexcept;
    [[nodiscard]] std::size_t CaptureBytes() const;
    [[nodiscard]] std::size_t CaptureBytes(std::size_t boundary) const;
    [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Capture();
    void PreparePrefill(std::size_t tokens);
    [[nodiscard]] ComponentCacheMetrics Metrics() const;
    /// `canonical_min_pass`: see cache::CapturePlanRequest (0 = off).
    [[nodiscard]] std::vector<std::size_t> PlannedCaptures(
        std::size_t stable, std::size_t canonical_min_pass = 0) const;

  private:
    friend class ComponentTextCache;
    [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> CaptureAt(int slot);
    std::size_t PublishAt(int slot, std::vector<ContinuationToken>,
                          std::shared_ptr<const ContinuationSnapshot>, bool);
    std::unique_ptr<Impl> impl_;
  };
  ComponentTextCache(std::shared_ptr<TextModelRunner>, std::size_t,
                     std::size_t ram_bytes,
                     const std::optional<TextRunnerDiskCacheOptions>&,
                     bool automatic_ram = false);
  ~ComponentTextCache();
  [[nodiscard]] std::unique_ptr<Lease> Acquire(
      std::span<const ContinuationToken>,
      const ContinuationCache::CancellationCheck&,
      std::shared_ptr<const TextPromptContext>, bool, std::size_t, bool);
  // A disk job is writing a prefix of the prompt much deeper than any
  // restorable boundary; admission may wait for it instead of prefilling.
  // A nonzero checkpoint ID follows that one job, even if another deeper job
  // is submitted later. Its current gain may shrink as usable cache improves.
  [[nodiscard]] std::optional<TextPendingPublication> PendingPublication(
      std::span<const ContinuationToken> prompt,
      const TextPromptContext* context, std::uint64_t checkpoint_id = 0) const;
  [[nodiscard]] std::size_t CachedPrefixTokens(
      std::span<const ContinuationToken>, const TextPromptContext*,
      bool common = false) const;
  [[nodiscard]] std::size_t capacity() const noexcept;

private:
  std::unique_ptr<Impl> impl_;
};

// Only one implementation exists for a pool. Legacy models keep their old
// lease; converted models use the component store and never construct it.
class ServingCacheLease {
public:
  ServingCacheLease(ContinuationCache::Lease lease)
      : legacy_(std::move(lease)) {}
  ServingCacheLease(std::unique_ptr<ComponentTextCache::Lease> lease)
      : component_(std::move(lease)) {}
  ServingCacheLease(ServingCacheLease&&) noexcept = default;
  ServingCacheLease& operator=(ServingCacheLease&&) noexcept = default;
  [[nodiscard]] explicit operator bool() const noexcept {
    return component_ || bool(legacy_);
  }
  [[nodiscard]] bool component() const noexcept { return bool(component_); }
  [[nodiscard]] ContinuationState& state() const;
  [[nodiscard]] bool cache_hit() const noexcept;
  [[nodiscard]] std::size_t cached_tokens() const noexcept;
  [[nodiscard]] std::size_t restored_snapshot_bytes() const noexcept;
  [[nodiscard]] double restore_ms() const noexcept;
  [[nodiscard]] bool restored_from_disk() const noexcept;
  [[nodiscard]] ContinuationLookup lookup() const noexcept;
  [[nodiscard]] bool HasSnapshotFor(std::span<const ContinuationToken>) const;
  void AdoptRestoredPrefix(std::size_t, std::size_t, double);
  [[nodiscard]] bool TryReserveSnapshot(
      std::size_t, std::size_t, bool = false,
      SnapshotPurpose = SnapshotPurpose::kContinuation,
      std::span<const ContinuationToken> = {}, bool bound = false);
  void SkipSnapshot(SnapshotEventReason, std::size_t, std::size_t) noexcept;
  std::size_t PublishSnapshot(std::vector<ContinuationToken>,
                              std::shared_ptr<const ContinuationSnapshot>,
                              bool = false);
  std::size_t Commit(std::vector<ContinuationToken>,
                     std::shared_ptr<const ContinuationSnapshot> = {},
                     std::vector<ContinuationToken> = {});
  void Invalidate() noexcept;
  [[nodiscard]] std::size_t CaptureBytes() const;
  [[nodiscard]] std::size_t CaptureBytes(std::size_t boundary) const;
  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Capture();
  /// Dual in-pass captures: component-cache-only second
  /// reservation/capture/publish for the earlier P boundary.
  [[nodiscard]] bool TryReserveSecondSnapshot(
      std::size_t, std::size_t, SnapshotPurpose,
      std::span<const ContinuationToken>);
  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> CaptureSecond();
  std::size_t PublishSecondSnapshot(std::vector<ContinuationToken>,
                                    std::shared_ptr<const ContinuationSnapshot>,
                                    bool);
  /// Grid in-pass captures: component-cache-only, one view at a time.
  [[nodiscard]] bool TryReserveGridSnapshot(std::size_t, std::size_t,
                                            SnapshotPurpose,
                                            std::span<const ContinuationToken>);
  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> CaptureGrid();
  std::size_t PublishGridSnapshot(std::vector<ContinuationToken>,
                                  std::shared_ptr<const ContinuationSnapshot>);
  void PreparePrefill(std::size_t tokens);
  [[nodiscard]] std::optional<ComponentCacheMetrics> Metrics() const;
  [[nodiscard]] std::vector<std::size_t> PlannedCaptures(
      std::size_t stable, std::size_t canonical_min_pass = 0) const;

private:
  ContinuationCache::Lease legacy_;
  std::unique_ptr<ComponentTextCache::Lease> component_;
};
/// SUPERROC_TAIL_CAPTURE: tokens before the prompt end for one optional late
/// prompt checkpoint (0 = off). Read once from the environment.
std::size_t SuperrocTailCaptureTokens();
/// Dual in-pass checkpoints: the earlier in-pass boundary
/// P = (prompt_tokens - tail_tokens) / 64 * 64, valid only strictly between the
/// reused frontier and the stable capture target: at least 512 fed tokens
/// before it, at least 64 tokens below the target, the target strictly inside
/// the prompt, and tail_tokens within 192 (a wider tail would leave P more
/// than kPairTailRows - 1 behind the pass end). nullopt keeps today's
/// single-capture behaviour.
std::optional<std::size_t> SuperrocTailPoint(std::size_t prompt_tokens,
                                             std::size_t tail_tokens,
                                             std::size_t reused,
                                             std::size_t stable);

}  // namespace superroc::server
#endif
