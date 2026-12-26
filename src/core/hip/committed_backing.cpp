#include "src/core/hip/committed_backing.hpp"

#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/core/hip/host_allocations.hpp"

namespace superroc::hip {
namespace detail {
namespace {
struct CommittedPages {
  void* data{};
  int pin{-1};
  // True when the pages are a GPU-driver buffer (the default backing).
  bool gtt{false};
  explicit operator bool() const { return data != nullptr; }
};

// A mapping of `bytes` that starts on a 2 MiB boundary, so that its first
// touch can be served with huge pages.
void* MapHugeAligned(std::size_t bytes) {
  constexpr std::size_t huge = 2ULL << 20;
  if (bytes > std::numeric_limits<std::size_t>::max() - huge)
    return MAP_FAILED;
  auto* const base = static_cast<std::byte*>(
      mmap(nullptr, bytes + huge, PROT_READ | PROT_WRITE,
           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  if (base == MAP_FAILED)
    return MAP_FAILED;
  const auto address = reinterpret_cast<std::uintptr_t>(base);
  const std::size_t head = (huge - address % huge) % huge;
  if (head != 0)
    munmap(base, head);
  munmap(base + head + bytes, huge - head);
  return base + head;
}

// Maps and touches `bytes` of anonymous memory: ordinary pages that are opted
// out of THP, or huge pages from a 2 MiB boundary. Null when the mapping or
// its population fails.
void* MapPopulated(std::size_t bytes, bool huge) {
  constexpr std::size_t page = 4096;
  const auto workers = std::min<std::size_t>(4, bytes / (128ULL << 20));
  void* data = huge ? MapHugeAligned(bytes)
                    : mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (data == MAP_FAILED)
    return nullptr;
  // Kernels built without THP reject either advice with EINVAL; their pages
  // cannot be promoted. All other failures must release the mapping.
  if (madvise(data, bytes, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE) != 0 &&
      errno != EINVAL) {
    munmap(data, bytes);
    return nullptr;
  }
  std::atomic<bool> populated{true};
  const auto populate = [&](std::size_t begin, std::size_t end) {
    // A long population call holds the process's mapping lock while faulting
    // pages. Bound each call so request-side heap growth can make progress.
    constexpr std::size_t piece = 64ULL << 10;
    for (auto offset = begin; offset < end; offset += piece) {
      if (!populated.load(std::memory_order_relaxed))
        break;
      if (madvise(static_cast<std::byte*>(data) + offset,
                  std::min(piece, end - offset), MADV_POPULATE_WRITE) != 0) {
        populated.store(false, std::memory_order_relaxed);
        break;
      }
    }
  };
  if (workers >= 2) {
    // Large serial page faults can hold up inference even when growth runs
    // on a background thread. Populate disjoint page ranges, then join
    // before registering or exposing any of the backing.
    std::array<std::jthread, 3> faults;
    std::size_t next = 0;
    for (std::size_t i = 0; i + 1 < workers; ++i) {
      const auto end = (bytes / page) * (i + 1) / workers * page;
      try {
        faults[i] = std::jthread(populate, next, end);
      } catch (...) {
        // Thread exhaustion falls back to populating the remaining range
        // here. Every started worker still joins before registration.
        break;
      }
      next = end;
    }
    populate(next, bytes);
  } else
    populate(0, bytes);
  if (!populated.load(std::memory_order_relaxed)) {
    munmap(data, bytes);
    return nullptr;
  }
  return data;
}

// Driver buffers are the default backing: hipHostMalloc returns memory the
// GPU driver owns when the runtime's host buffers come from the driver
// (HSA_USERPTR_FOR_PAGED_MEM=0, set by gpu_runtime_environment.hpp). The
// kernel neither migrates nor reclaims those pages, so no long-term pin,
// memory lock or huge-page layout is needed. SUPERROC_BACKING_GTT=0 selects
// registered anonymous pages; any other runtime setting selects them too,
// because hipHostMalloc memory is then movable.
bool BackingFromDriver() {
  static const bool on = [] {
    const char* choice = std::getenv("SUPERROC_BACKING_GTT");
    const char* runtime = std::getenv("HSA_USERPTR_FOR_PAGED_MEM");
    const bool refused = choice != nullptr && std::strcmp(choice, "0") == 0;
    const bool driver = runtime != nullptr && std::strcmp(runtime, "0") == 0;
    const bool use = !refused && driver;
    std::fprintf(stderr,
                 "cache backing: %s (SUPERROC_BACKING_GTT=%s, "
                 "HSA_USERPTR_FOR_PAGED_MEM=%s)\n",
                 use ? "GPU driver buffers" : "registered host pages",
                 choice != nullptr ? choice : "unset",
                 runtime != nullptr ? runtime : "unset");
    return use;
  }();
  return on;
}
// Allocates `bytes` from the driver and zeroes it, which also maps every page
// for the CPU now instead of on first use (same worker split as MapPopulated).
// Empty on failure.
CommittedPages CommitDriverPages(std::size_t bytes) {
  void* data = nullptr;
  if (hipHostMalloc(&data, bytes, hipHostMallocDefault) != hipSuccess ||
      data == nullptr) {
    (void)hipGetLastError();
    return {};
  }
  constexpr std::size_t page = 4096;
  const auto workers = std::min<std::size_t>(4, bytes / (128ULL << 20));
  const auto zero = [data](std::size_t begin, std::size_t end) {
    std::memset(static_cast<std::byte*>(data) + begin, 0, end - begin);
  };
  if (workers >= 2) {
    std::array<std::jthread, 3> threads;
    std::size_t next = 0;
    for (std::size_t i = 0; i + 1 < workers; ++i) {
      const auto end = (bytes / page) * (i + 1) / workers * page;
      try {
        threads[i] = std::jthread(zero, next, end);
      } catch (...) {
        break;
      }
      next = end;
    }
    zero(next, bytes);
  } else {
    zero(0, bytes);
  }
  CommittedPages pages;
  pages.data = data;
  pages.gtt = true;
  return pages;
}

// Anonymous pages, then registered with the GPU. With a long-term pin:
// ordinary pages, opted out of THP before population, because a later
// huge-page promotion would invalidate the GPU mapping. Without one (a
// container that filters io_uring, or a locked-memory limit below this size)
// the kernel would migrate ordinary pages under the mapping whenever it
// compacts memory; it leaves huge pages alone, so the backing is then built
// from huge pages from its first touch and locked against swap where the
// limit allows.
CommittedPages CommitPages(std::size_t bytes) {
  if (BackingFromDriver())
    return CommitDriverPages(bytes);
  void* data = nullptr;
  int pin = -1;
  if (LongTermPinsAvailable()) {
    // A population that fails is out of memory: the other layout would need
    // the same pages, so it is reported, not retried. Only a refused pin
    // goes on to the huge-page layout.
    data = MapPopulated(bytes, false);
    if (data == nullptr)
      return {};
    pin = PinHostPages(data, bytes);
    if (pin < 0) {
      munmap(data, bytes);
      data = nullptr;
    }
  }
  if (data == nullptr) {
    data = MapPopulated(bytes, true);
    if (data == nullptr)
      return {};
#if defined(MLOCK_ONFAULT)
    (void)mlock2(data, bytes, MLOCK_ONFAULT);
#endif
  }
  // SUPERROC_CACHE_MAPPED=1: register the backing with a device alias so the
  // snapshot copy writes it from a kernel instead of a staged device-to-host
  // transfer. The bytes are the same.
  static const bool mapped = [] {
    const char* v = std::getenv("SUPERROC_CACHE_MAPPED");
    const bool set = v != nullptr && v[0] == '1' && v[1] == '\0';
    if (set)
      std::fprintf(
          stderr,
          "SUPERROC_CACHE_MAPPED 1 (cache backing mapped for kernel writes)\n");
    return set;
  }();
  if (hipHostRegister(data, bytes,
                      mapped ? hipHostRegisterMapped
                             : hipHostRegisterDefault) != hipSuccess) {
    UnpinHostPages(pin);
    munmap(data, bytes);
    return {};
  }
  return {data, pin};
}
void ReleasePages(CommittedPages pages, std::size_t bytes) {
  if (pages.gtt) {
    (void)hipHostFree(pages.data);
    return;
  }
  (void)hipHostUnregister(pages.data);
  UnpinHostPages(pages.pin);
  munmap(pages.data, bytes);
}
}  // namespace
struct BackingState {
  cache::ResourceCharge metadata;
  // Fixed capacity; entries below `committed` are published and never move.
  std::unique_ptr<cache::ResourceCharge[]> blocks;
  std::unique_ptr<CommittedPages[]> segments;
  std::size_t capacity{}, segment_blocks{}, block_bytes{};
  std::atomic<std::size_t> committed{}, next{};
  std::atomic<std::size_t> pinned_bytes{};
  // Keep private states apart from longer-lived KV rows. Rows and tails grow
  // forward so restore can still join adjacent ranges into large transfers.
  // Both cursors can use the whole pool; there is no partition or extra budget.
  std::atomic<std::size_t> next_private{
      std::numeric_limits<std::size_t>::max()};
  cache::ResourceLedger* ledger{};
  std::function<bool(std::size_t)> admit_segment;
  std::mutex growth;
  std::atomic<bool> growing_ahead{};
  std::byte* Address(std::size_t index) const {
    return static_cast<std::byte*>(segments[index / segment_blocks].data) +
           index % segment_blocks * block_bytes;
  }
  std::size_t SegmentBytes(std::size_t segment) const {
    return std::min(segment_blocks, capacity - segment * segment_blocks) *
           block_bytes;
  }
  std::size_t SegmentCount() const {
    const auto blocks = committed.load(std::memory_order_acquire);
    return (blocks + segment_blocks - 1) / segment_blocks;
  }
  // Commits the next segment unless another thread already grew past `seen`.
  // True means the caller should search again.
  bool Grow(std::size_t seen) {
    const std::lock_guard lock(growth);
    const auto first = committed.load(std::memory_order_acquire);
    if (first != seen)
      return true;
    if (first == capacity)
      return false;
    const auto count = std::min(segment_blocks, capacity - first);
    if (admit_segment && !admit_segment(count * block_bytes))
      return false;
    std::vector<cache::ResourceReservation> reservations;
    try {
      reservations.reserve(count);
      for (std::size_t i = 0; i < count; ++i)
        reservations.push_back(ledger->Reserve(
            cache::ResourceCategory::kBackingFree, block_bytes));
    } catch (const std::bad_alloc&) {
      return false;
    }
    auto& data = segments[first / segment_blocks];
    data = CommitPages(count * block_bytes);
    if (!data)
      return false;
    try {
      for (std::size_t i = 0; i < count; ++i)
        blocks[first + i] = reservations[i].Convert();
    } catch (const std::bad_alloc&) {
      // Free before the converted charges unwind, as at initialization.
      ReleasePages(data, count * block_bytes);
      data = {};
      for (std::size_t i = 0; i < count; ++i)
        blocks[first + i] = {};
      return false;
    }
    if (data.pin >= 0 || data.gtt)
      pinned_bytes.fetch_add(count * block_bytes, std::memory_order_relaxed);
    committed.store(first + count, std::memory_order_release);
    return true;
  }
  ~BackingState() {
    // Physical storage is freed before its original committed charges.
    if (segments)
      for (std::size_t i = 0; i < SegmentCount(); ++i)
        ReleasePages(segments[i], SegmentBytes(i));
  }
};
}  // namespace detail

BackingPin::BackingPin(std::shared_ptr<detail::BackingState> state,
                       cache::PersistencePin pin)
    : state_(std::move(state)), pin_(std::move(pin)) {}
BackingPin& BackingPin::operator=(const BackingPin& other) {
  if (this != &other) {
    pin_ = {};
    state_ = other.state_;
    pin_ = other.pin_;
  }
  return *this;
}
BackingPin& BackingPin::operator=(BackingPin&& other) noexcept {
  if (this != &other) {
    pin_ = {};
    state_ = std::move(other.state_);
    pin_ = std::move(other.pin_);
  }
  return *this;
}
BackingBlock::BackingBlock(std::shared_ptr<detail::BackingState> state,
                           std::size_t index, std::size_t blocks,
                           cache::ResourceReservation reservation)
    : state_(std::move(state)),
      index_(index),
      blocks_(blocks),
      reservation_(std::move(reservation)) {}
BackingBlock& BackingBlock::operator=(BackingBlock&& other) noexcept {
  if (this != &other) {
    reservation_ = {};
    charge_ = {};
    state_ = std::move(other.state_);
    index_ = other.index_;
    blocks_ = other.blocks_;
    reservation_ = std::move(other.reservation_);
    charge_ = std::move(other.charge_);
  }
  return *this;
}
std::span<std::byte> BackingBlock::Bytes() const {
  if (!state_)
    throw std::logic_error("empty backing block");
  return {state_->Address(index_), blocks_ * state_->block_bytes};
}
cache::ResourceAllocationInfo BackingBlock::Info() const {
  return reservation_ ? reservation_.Info() : charge_.Info();
}
void BackingBlock::Convert() {
  charge_ = reservation_.Convert();
}
cache::Payload BackingBlock::TakePayload() && {
  if (!charge_ || reservation_)
    throw std::logic_error("backing capture has not completed");
  const auto bytes = Bytes();
  auto owner = std::shared_ptr<const void>(std::move(state_), bytes.data());
  return cache::Payload::Committed(std::move(charge_), std::move(owner));
}
std::shared_ptr<cache::BorrowedRows> BackingBlock::Borrow(
    cache::SlotLease& lease, cache::ComponentId component, cache::Rows first,
    cache::Rows end, std::size_t payload_bytes,
    std::span<const std::byte> source) && {
  auto buffer = Bytes();
  if (!reservation_ || payload_bytes > buffer.size())
    throw std::invalid_argument("invalid borrowed backing block");
  auto owner = std::shared_ptr<const void>(std::move(state_), buffer.data());
  return lease.Borrow(component, first, end, std::move(reservation_),
                      std::move(owner), buffer.first(payload_bytes), source);
}
BackingPin BackingBlock::PinPersistence() const {
  return BackingPin(state_, reservation_ ? reservation_.PinPersistence()
                                         : charge_.PinPersistence());
}

CommittedBackingPool::CommittedBackingPool(cache::ResourceLedger& ledger,
                                           BackingPoolConfig config) {
  constexpr std::size_t page = 4096;
  if (!config.block_bytes || config.block_bytes % page ||
      config.metadata_headroom_bytes > config.ram_bytes ||
      config.segment_bytes % config.block_bytes ||
      (config.segment_bytes && config.segment_bytes < config.block_bytes))
    throw std::invalid_argument("invalid committed backing budget/block size");
  const auto count =
      (config.ram_bytes - config.metadata_headroom_bytes) / config.block_bytes;
  // Headroom also covers the ledger's per-block allocations, borrower tokens,
  // pins and allocator overhead. Leave ample space rather than count payload
  // bytes twice. Future store/index metadata needs its own budget share.
  constexpr std::size_t metadata_per_block = 1024;
  if (config.metadata_headroom_bytes < sizeof(detail::BackingState) ||
      count > (config.metadata_headroom_bytes - sizeof(detail::BackingState)) /
                  metadata_per_block)
    throw std::invalid_argument("insufficient backing metadata headroom");
  auto metadata = ledger.Reserve(cache::ResourceCategory::kMetadata,
                                 config.metadata_headroom_bytes);
  auto state = std::make_shared<detail::BackingState>();
  state->metadata = metadata.Convert();
  state->block_bytes = config.block_bytes;
  state->capacity = count;
  state->segment_blocks = config.segment_bytes
                              ? config.segment_bytes / config.block_bytes
                              : std::max<std::size_t>(count, 1);
  state->blocks = std::make_unique<cache::ResourceCharge[]>(count);
  state->segments = std::make_unique<detail::CommittedPages[]>(
      (count + state->segment_blocks - 1) / state->segment_blocks + 1);
  state->ledger = &ledger;
  state->admit_segment = std::move(config.admit_segment);
  if (!config.segment_bytes && count) {
    std::vector<cache::ResourceReservation> reservations;
    reservations.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
      reservations.push_back(ledger.Reserve(
          cache::ResourceCategory::kBackingFree, config.block_bytes));
    auto& data = state->segments[0];
    try {
      data = detail::CommitPages(count * config.block_bytes);
      if (!data)
        throw std::runtime_error("cannot commit pinned cache backing");
      for (std::size_t i = 0; i < count; ++i)
        state->blocks[i] = reservations[i].Convert();
    } catch (...) {
      // Convert may fail after pages commit. Free before pending reservations
      // or converted charges unwind, preserving physical-byte accounting.
      if (data) {
        detail::ReleasePages(data, count * config.block_bytes);
        data = {};
      }
      for (std::size_t i = 0; i < count; ++i)
        state->blocks[i] = {};
      throw;
    }
    if (data.pin >= 0 || data.gtt)
      state->pinned_bytes.store(count * config.block_bytes,
                                std::memory_order_relaxed);
    state->committed.store(count, std::memory_order_release);
  }
  state_ = std::move(state);
}
bool CommittedBackingPool::CanFit(
    std::span<const cache::PayloadRequest> payloads) const {
  std::size_t needed = 0;
  for (const auto& payload : payloads) {
    const auto blocks =
        payload.bytes ? 1 + (payload.bytes - 1) / state_->block_bytes : 1;
    if (blocks > std::min(state_->segment_blocks, state_->capacity) ||
        blocks > state_->capacity - needed)
      return false;
    needed += blocks;
  }
  // Read the committed frontier first. Concurrent growth can then only
  // overestimate available space, leaving final admission to TryAcquire.
  const auto uncommitted =
      state_->capacity - state_->committed.load(std::memory_order_acquire);
  if (needed <= uncommitted)
    return true;
  // Other pools on this ledger can also make this bound optimistic. It must
  // never reject a capture whose physical allocations could fit.
  const auto free = state_->ledger->Snapshot().bytes[static_cast<std::size_t>(
                        cache::ResourceCategory::kBackingFree)] /
                    state_->block_bytes;
  return needed - uncommitted <= free;
}
std::optional<BackingBlock> CommittedBackingPool::TryAcquire(
    cache::ResourceCategory category, std::size_t payload_bytes) {
  if (category != cache::ResourceCategory::kBackingAssigned &&
      category != cache::ResourceCategory::kPrivateState &&
      category != cache::ResourceCategory::kPrivateTail)
    throw std::invalid_argument("invalid backing assignment category");
  const auto blocks =
      payload_bytes ? 1 + (payload_bytes - 1) / state_->block_bytes : 1;
  const auto segment = state_->segment_blocks;
  if (blocks > std::min(segment, state_->capacity))
    return std::nullopt;
  const bool from_end = category == cache::ResourceCategory::kPrivateState;
  auto& cursor = from_end ? state_->next_private : state_->next;
  while (true) {
    const auto count = state_->committed.load(std::memory_order_acquire);
    auto i = cursor.load(std::memory_order_relaxed);
    if (i >= count)
      i = from_end && count ? count - 1 : 0;
    // A growing pool is usually full when a capture misses. The ledger's free
    // backing bounds this pool's, so skip a scan that cannot succeed: it
    // costs one ledger lock per committed block.
    const auto free_bytes =
        state_->ledger->Snapshot().bytes[static_cast<std::size_t>(
            cache::ResourceCategory::kBackingFree)];
    const bool may_fit = free_bytes >= blocks * state_->block_bytes;
    for (std::size_t tried = 0; may_fit && blocks <= count && tried < count;) {
      // Search one physical segment under one ledger lock instead of locking
      // separately for each block in a large, fragmented cache.
      auto begin = from_end ? i / segment * segment : i;
      auto limit =
          from_end ? i + 1 : std::min(count, (i / segment + 1) * segment);
      // After wrapping, inspect each possible start/end only once. Include
      // the rest of a grouped allocation, but do not retry a reservation
      // that already failed earlier in this scan.
      const auto candidates = std::min(count - tried, limit - begin);
      const auto length =
          candidates + std::min(blocks - 1, limit - begin - candidates);
      if (from_end)
        begin = limit - length;
      else
        limit = begin + length;
      const auto range =
          std::span(state_->blocks.get(), count).subspan(begin, limit - begin);
      const auto offset =
          cache::ResourceCharge::FindFreeBacking(range, blocks, from_end);
      if (offset < range.size()) {
        try {
          auto reservation = cache::ResourceCharge::ReserveBacking(
              range.subspan(offset, blocks), category);
          const auto first = begin + offset;
          cursor.store(from_end
                           ? (first ? first - 1
                                    : std::numeric_limits<std::size_t>::max())
                           : (first + blocks == count ? 0 : first + blocks),
                       std::memory_order_relaxed);
          return BackingBlock(state_, first, blocks, std::move(reservation));
        } catch (const std::bad_alloc&) {
          // A racing assignment or injected bookkeeping failure is atomic.
        }
      }
      const auto step = offset == range.size() ? range.size()
                        : from_end ? range.size() - (offset + blocks) + 1
                                   : offset + 1;
      tried += step;
      i = from_end ? (step > i ? count - 1 : i - step)
                   : (i + step >= count ? 0 : i + step);
    }
    if (!state_->Grow(count))
      return std::nullopt;
  }
}
void CommittedBackingPool::GrowAhead(std::size_t reserve_bytes) {
  const auto committed = state_->committed.load(std::memory_order_acquire);
  if (!reserve_bytes || committed == state_->capacity ||
      state_->growing_ahead.load(std::memory_order_acquire))
    return;
  const auto free_bytes =
      state_->ledger->Snapshot().bytes[static_cast<std::size_t>(
          cache::ResourceCategory::kBackingFree)];
  const auto target_bytes =
      std::min(reserve_bytes, state_->capacity * state_->block_bytes);
  if (free_bytes >= target_bytes)
    return;
  const std::lock_guard lock(ahead_mutex_);
  if (state_->growing_ahead.exchange(true))
    return;
  if (ahead_.joinable())
    ahead_.join();
  try {
    ahead_ = std::jthread([state = state_, committed, target_bytes] {
      try {
        auto seen = committed;
        while (state->ledger->Snapshot().bytes[static_cast<std::size_t>(
                   cache::ResourceCategory::kBackingFree)] < target_bytes) {
          if (!state->Grow(seen))
            break;
          seen = state->committed.load(std::memory_order_acquire);
        }
      } catch (...) {
      }
      state->growing_ahead.store(false);
    });
  } catch (...) {
    state_->growing_ahead.store(false);
  }
}
void CommittedBackingPool::WaitForGrowth() {
  const std::lock_guard lock(ahead_mutex_);
  if (ahead_.joinable())
    ahead_.join();
}
std::size_t CommittedBackingPool::CapacityBytes() const noexcept {
  return state_->capacity * state_->block_bytes;
}
std::size_t CommittedBackingPool::BlockCount() const noexcept {
  return state_->committed.load(std::memory_order_acquire);
}
std::size_t CommittedBackingPool::CommittedBytes() const noexcept {
  return BlockCount() * state_->block_bytes;
}
std::size_t CommittedBackingPool::PageCommitAllocations() const noexcept {
  return state_->SegmentCount();
}
std::size_t CommittedBackingPool::LongTermPinnedBytes() const noexcept {
  return state_->pinned_bytes.load(std::memory_order_relaxed);
}

}  // namespace superroc::hip
