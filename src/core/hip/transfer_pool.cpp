#include "src/core/hip/transfer_pool.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/core/hip/snapshot_transfer.hpp"

namespace superroc::hip {
namespace {
void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}
bool Gathering(hipStream_t);
}  // namespace
namespace detail {
struct TransferPoolState {
  struct Slot {
    hipStream_t stream{};
    hipEvent_t event{};
    bool busy{};
    bool failed{};
  };
  std::mutex mutex;
  std::vector<Slot> slots;
  ~TransferPoolState() {
    for (auto& slot : slots) {
      if (slot.stream) {
        (void)hipStreamSynchronize(slot.stream);
        (void)hipStreamDestroy(slot.stream);
      }
      if (slot.event)
        (void)hipEventDestroy(slot.event);
    }
  }
};
struct TransferLease {
  std::shared_ptr<TransferPoolState> state;
  std::size_t index;
  std::atomic<bool> failed{false};
  std::atomic<bool> settled{false};
  bool sealed{};
  bool claimed{};
  TransferLease(std::shared_ptr<TransferPoolState> state, std::size_t index)
      : state(std::move(state)), index(index) {}
  auto& Slot() const { return state->slots[index]; }
  cache::TransferResult Drain() noexcept {
    if (hipStreamSynchronize(Slot().stream) != hipSuccess)
      failed = true;
    return failed ? cache::TransferResult::kFailed
                  : cache::TransferResult::kSucceeded;
  }
  ~TransferLease() {
    // Metadata allocation may fail before any slot is claimed. Such a lease
    // must neither synchronize nor release another borrower's stream.
    if (!claimed)
      return;
    (void)Drain();
    const std::lock_guard lock(state->mutex);
    Slot().failed = failed;
    Slot().busy = false;
  }
};
}  // namespace detail
namespace {
class TransferSignal final : public cache::CompletionSignal {
public:
  explicit TransferSignal(std::shared_ptr<detail::TransferLease> lease)
      : lease_(std::move(lease)) {}
  bool Ready() const noexcept override {
    const auto status = hipEventQuery(lease_->Slot().event);
    if (status != hipSuccess && status != hipErrorNotReady)
      lease_->failed = true;
    // A query error is not proof that buffer access has stopped.
    return status == hipSuccess;
  }
  cache::TransferResult Wait() noexcept override {
    // Later completions on one lease observe the first wait. That wait is
    // issued only after every record on the stream, so it covers them all.
    if (lease_->settled.load(std::memory_order_acquire))
      return lease_->failed.load(std::memory_order_relaxed)
                 ? cache::TransferResult::kFailed
                 : cache::TransferResult::kSucceeded;
    if (hipEventSynchronize(lease_->Slot().event) != hipSuccess)
      lease_->failed = true;
    const auto drained = lease_->Drain();
    lease_->settled.store(true, std::memory_order_release);
    return drained;
  }

private:
  std::shared_ptr<detail::TransferLease> lease_;
};
}  // namespace

TransferStream::TransferStream(std::shared_ptr<detail::TransferLease> lease)
    : lease_(std::move(lease)) {}
TransferStream::~TransferStream() {
  (void)Synchronize();
}
static bool RepeatOnOneStream() {
  static const bool on = [] {
    const char* text = std::getenv("SUPERROC_CACHE_FG_BATCH");
    return text != nullptr && text[0] == '1' && text[1] == '\0';
  }();
  return on;
}
hipStream_t TransferStream::Native() const {
  if (lease_->failed || (lease_->sealed && !RepeatOnOneStream()))
    throw std::logic_error("transfer stream is sealed or failed");
  return lease_->Slot().stream;
}
void TransferStream::BeginGather() {
  lease_->settled.store(false, std::memory_order_release);
  ::superroc::hip::BeginGather(Native());
}
bool TransferStream::EndGather() {
  if (::superroc::hip::EndGather() != hipSuccess)
    lease_->failed = true;
  if (hipEventRecord(lease_->Slot().event, lease_->Slot().stream) != hipSuccess)
    lease_->failed = true;
  lease_->settled.store(true, std::memory_order_release);
  return !lease_->failed.load(std::memory_order_relaxed);
}
cache::TransferResult TransferStream::Synchronize() noexcept {
  return lease_->Drain();
}
cache::Completion TransferStream::Complete() {
  const auto stream = Native();
  // Allocate host metadata before recording; on an allocation failure the
  // caller still owns the stream and must drain any Native work.
  auto signal = std::make_unique<TransferSignal>(lease_);
  // One gather kernel covers these copies. Recording here is the host cost.
  if (Gathering(stream))
    return cache::Completion(std::move(signal));
  const auto status = hipEventRecord(lease_->Slot().event, stream);
  if (!RepeatOnOneStream())
    lease_->sealed = true;
  if (status != hipSuccess) {
    lease_->failed = true;
    (void)Synchronize();
    Check(status);
  }
  return cache::Completion(std::move(signal));
}
cache::Completion TransferStream::Copy(void* destination, const void* source,
                                       std::size_t bytes,
                                       CopyDirection direction,
                                       std::size_t piece_bytes) {
  const auto stream = Native();
  if (!piece_bytes || (bytes && (!destination || !source)) ||
      (direction != CopyDirection::kDeviceToHost &&
       direction != CopyDirection::kHostToDevice))
    throw std::invalid_argument("invalid bounded transfer");
  const auto kind = direction == CopyDirection::kDeviceToHost
                        ? hipMemcpyDeviceToHost
                        : hipMemcpyHostToDevice;
  try {
    for (std::size_t offset = 0; offset < bytes;) {
      const auto piece = std::min(piece_bytes, bytes - offset);
      const auto status = hipMemcpyAsync(
          static_cast<std::byte*>(destination) + offset,
          static_cast<const std::byte*>(source) + offset, piece, kind, stream);
      if (status != hipSuccess)
        lease_->failed = true;
      Check(status);
      offset += piece;
    }
    return Complete();
  } catch (...) {
    // Includes host metadata failure after some copies were already queued.
    (void)Synchronize();
    throw;
  }
}
TransferPool::TransferPool(std::size_t capacity) {
  if (!capacity)
    throw std::invalid_argument("transfer pool requires a nonzero capacity");
  auto state = std::make_shared<detail::TransferPoolState>();
  state->slots.resize(capacity);
  for (auto& slot : state->slots) {
    Check(hipStreamCreateWithFlags(&slot.stream, hipStreamNonBlocking));
    Check(hipEventCreateWithFlags(&slot.event, hipEventDisableTiming));
  }
  state_ = std::move(state);
}
std::unique_ptr<TransferStream> TransferPool::TryAcquire() {
  const std::lock_guard lock(state_->mutex);
  for (std::size_t i = 0; i < state_->slots.size(); ++i) {
    auto& slot = state_->slots[i];
    if (slot.busy || slot.failed)
      continue;
    auto lease = std::make_shared<detail::TransferLease>(state_, i);
    // An unclaimed lease has no return-to-pool action on allocation failure.
    auto stream = std::unique_ptr<TransferStream>(new TransferStream(lease));
    slot.busy = true;
    lease->claimed = true;
    return stream;
  }
  return nullptr;
}

namespace {
struct GatherState {
  hipStream_t stream{};
  CopyDesc* descs{};
  std::uint32_t capacity{}, count{};
  std::uint64_t bytes{};
  bool active{};
  std::uintptr_t base_host{}, base_dev{}, base_end{};
  std::chrono::steady_clock::time_point started{};
  ~GatherState() {
    if (descs)
      (void)hipHostFree(descs);
  }
};
GatherState& Gather() {
  thread_local GatherState state;
  return state;
}
GatherLauncher& Launcher() {
  static GatherLauncher launcher = nullptr;
  return launcher;
}
void* Alias(GatherState& g, void* dst, std::size_t n) {
  const auto h = reinterpret_cast<std::uintptr_t>(dst), need = h + n;
  if (g.base_end && h >= g.base_host && need <= g.base_end)
    return reinterpret_cast<void*>(g.base_dev + (h - g.base_host));
  void* dev = nullptr;
  if (hipHostGetDevicePointer(&dev, dst, 0) != hipSuccess || !dev) {
    (void)hipGetLastError();
    return nullptr;
  }
  auto lo = h, hi = need;
  if (auto* maps = std::fopen("/proc/self/maps", "r")) {
    char line[256];
    while (std::fgets(line, sizeof line, maps)) {
      unsigned long a = 0, b = 0;
      if (std::sscanf(line, "%lx-%lx", &a, &b) == 2 && h >= a && need <= b) {
        lo = a;
        hi = b;
        break;
      }
    }
    std::fclose(maps);
  }
  const auto delta = reinterpret_cast<std::uintptr_t>(dev) - h;
  g.base_host = lo;
  g.base_dev = lo + delta;
  g.base_end = hi;
  return dev;
}
bool Gathering(hipStream_t stream) {
  const auto& g = Gather();
  return g.active && g.stream == stream;
}
}  // namespace
void BeginGather(hipStream_t stream) {
  auto& g = Gather();
  g.stream = stream;
  g.active = true;
  g.count = 0;
  g.bytes = 0;
  g.started = std::chrono::steady_clock::now();
}
bool GatherCopy(hipStream_t stream, void* dst_host, const void* src_device,
                std::size_t bytes) {
  auto& g = Gather();
  const auto dst_bits = reinterpret_cast<std::uintptr_t>(dst_host);
  const auto src_bits = reinterpret_cast<std::uintptr_t>(src_device);
  if (!g.active || stream != g.stream || !dst_host || !src_device || !bytes ||
      ((dst_bits | src_bits | bytes) & 15) != 0 || (bytes >> 4) > 0xffffffffu)
    return false;
  void* alias = Alias(g, dst_host, bytes);
  if (!alias || (reinterpret_cast<std::uintptr_t>(alias) & 15))
    return false;
  if (g.count == g.capacity) {
    const auto cap = g.capacity ? g.capacity * 2 : 1024u;
    CopyDesc* next = nullptr;
    if (hipHostMalloc(reinterpret_cast<void**>(&next), cap * sizeof(CopyDesc),
                      hipHostMallocMapped | hipHostMallocCoherent) !=
        hipSuccess) {
      (void)hipGetLastError();
      return false;
    }
    if (g.count)
      std::memcpy(next, g.descs, sizeof(CopyDesc) * g.count);
    if (g.descs)
      (void)hipHostFree(g.descs);
    g.descs = next;
    g.capacity = cap;
  }
  g.descs[g.count++] =
      CopyDesc{alias, src_device, static_cast<std::uint32_t>(bytes >> 4),
               static_cast<std::uint32_t>(bytes & 15)};
  g.bytes += bytes;
  return true;
}
hipError_t EndGather() {
  auto& g = Gather();
  if (!g.active)
    return hipSuccess;
  g.active = false;
  const auto submit_end = std::chrono::steady_clock::now();
  std::atomic_thread_fence(std::memory_order_release);
  hipError_t status = !g.count     ? hipSuccess
                      : Launcher() ? Launcher()(g.descs, g.count, g.stream)
                                   : hipErrorInvalidValue;
  const auto synced = hipStreamSynchronize(g.stream);
  if (status == hipSuccess)
    status = synced;
  static const bool copylog = [] {
    const char* value = std::getenv("SUPERROC_CACHE_COPYLOG");
    return value && value[0] == '1' && !value[1];
  }();
  if (copylog) {
    const auto us = [](auto a, auto b) {
      return static_cast<unsigned long long>(
          std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
    };
    std::fprintf(stderr,
                 "GATHER count=%u bytes=%llu submit_us=%llu kernel_us=%llu\n",
                 g.count, static_cast<unsigned long long>(g.bytes),
                 us(g.started, submit_end),
                 us(submit_end, std::chrono::steady_clock::now()));
    std::fflush(stderr);
  }
  return status;
}
void SetGatherLauncher(GatherLauncher launcher) {
  Launcher() = launcher;
}

}  // namespace superroc::hip
