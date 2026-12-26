#include "src/core/hip/state_memory.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cstdlib>
#include <string_view>
#include <system_error>
#include <utility>

namespace superroc::core::hip {
namespace {

int CurrentDevice() {
  int device = 0;
  return hipGetDevice(&device) == hipSuccess ? device : 0;
}

// Nothing when the driver does not say.
std::size_t DeviceAvailable() {
  std::size_t free = 0;
  std::size_t total = 0;
  return hipMemGetInfo(&free, &total) == hipSuccess ? free : 0;
}

}  // namespace

StateMemory::StateMemory(std::size_t most_bytes, Malloc malloc, Free free,
                         Sync sync, Available available)
    : most_bytes_(most_bytes),
      malloc_(malloc ? std::move(malloc)
                     : [](void** out,
                          std::size_t bytes) { return hipMalloc(out, bytes); }),
      free_(free ? std::move(free) : [](void* data) { return hipFree(data); }),
      sync_(sync ? std::move(sync) : [] { return hipDeviceSynchronize(); }),
      available_(available ? std::move(available) : DeviceAvailable) {}

StateMemory::~StateMemory() {
  DropSpares();
}

StateMemory& StateMemory::Shared() {
  // Never destroyed: states may outlive every static object.
  static auto* const memory = [] {
    std::size_t mb = 3072;
    if (const char* value = std::getenv("SUPERROC_STATE_SPARE_MB")) {
      const std::string_view text(value);
      std::size_t read = 0;
      const auto [end, error] =
          std::from_chars(text.data(), text.data() + text.size(), read);
      if (error == std::errc{} && end == text.data() + text.size())
        mb = std::min<std::size_t>(read, 65536);
    }
    return new StateMemory(mb << 20);
  }();
  return *memory;
}

std::size_t StateMemory::Rounded(std::size_t bytes) noexcept {
  const std::size_t step =
      std::max(std::bit_floor(bytes) / 8, std::size_t{2} << 20);
  return (bytes + step - 1) / step * step;
}

std::size_t StateMemory::Fitting(const std::vector<Piece>& spares,
                                 std::size_t bytes, int device) const {
  std::size_t best = spares.size();
  for (std::size_t i = 0; i < spares.size(); ++i) {
    const auto& spare = spares[i];
    if (spare.device == device && spare.bytes >= bytes &&
        spare.bytes <= bytes + bytes / 2 &&
        (best == spares.size() || spare.bytes < spares[best].bytes))
      best = i;
  }
  return best;
}

hipError_t StateMemory::Take(void** out, std::size_t bytes) noexcept {
  if (most_bytes_ == 0 || bytes < kMinBytes)
    return malloc_(out, bytes);
  try {
    const std::lock_guard<std::mutex> lock(mutex_);
    const int device = CurrentDevice();
    if (wanted_.size() < kMostPieces)
      wanted_.push_back(bytes);
    if (const auto at = Fitting(spares_, bytes, device); at != spares_.size()) {
      if (spares_[at].in_use) {
        if (const auto error = sync_(); error != hipSuccess)
          return error;
        for (auto& spare : spares_)
          spare.in_use = spare.in_use && spare.device != device;
      }
      taken_.insert_or_assign(spares_[at].data, spares_[at]);
      *out = spares_[at].data;
      spares_.erase(spares_.begin() + static_cast<std::ptrdiff_t>(at));
      return hipSuccess;
    }
    const std::size_t size = Rounded(bytes);
    taken_.reserve(taken_.size() + 1);
    void* data = nullptr;
    auto error = malloc_(&data, size);
    if (error != hipSuccess && !spares_.empty()) {
      DropSpares();
      error = malloc_(&data, size);
    }
    if (error != hipSuccess)
      return error;
    taken_.insert_or_assign(
        data, Piece{.data = data, .bytes = size, .device = device});
    *out = data;
    return hipSuccess;
  } catch (...) {
    return hipErrorOutOfMemory;
  }
}

hipError_t StateMemory::Give(void* piece) noexcept {
  if (piece == nullptr)
    return hipSuccess;
  try {
    const std::lock_guard<std::mutex> lock(mutex_);
    const auto found = taken_.find(piece);
    if (found != taken_.end()) {
      auto spare = found->second;
      taken_.erase(found);
      std::size_t held = 0;
      for (const auto& other : spares_)
        held += other.bytes;
      if (held + spare.bytes <= most_bytes_ && spares_.size() < kMostPieces) {
        spare.in_use = true;
        spares_.push_back(spare);
        return hipSuccess;
      }
    }
  } catch (...) {
    // Without room for the note the piece goes back to the driver.
  }
  return free_(piece);
}

void StateMemory::DropSpares() {
  for (const auto& spare : spares_)
    (void)free_(spare.data);
  spares_.clear();
}

void StateMemory::Refill(bool room,
                         const std::function<bool()>& stop) noexcept {
  if (most_bytes_ == 0)
    return;
  try {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (!room) {
      DropSpares();
      wanted_.clear();
      return;
    }
    // A turn that saved nothing says nothing about the next one.
    if (wanted_.empty())
      return;
    const int device = CurrentDevice();
    auto sizes = std::exchange(wanted_, {});
    std::ranges::sort(sizes, std::ranges::greater{});
    std::vector<Piece> kept;
    std::vector<std::size_t> missing;
    kept.reserve(kMostPieces);
    std::size_t held = 0;
    for (const std::size_t bytes : sizes) {
      const auto at = Fitting(spares_, bytes, device);
      if (at == spares_.size()) {
        missing.push_back(bytes);
        continue;
      }
      held += spares_[at].bytes;
      kept.push_back(spares_[at]);
      spares_.erase(spares_.begin() + static_cast<std::ptrdiff_t>(at));
    }
    DropSpares();
    spares_ = std::move(kept);
    for (const std::size_t bytes : missing) {
      const std::size_t size = Rounded(bytes);
      if (held + size > most_bytes_)
        continue;
      // On a card of its own the host's memory says nothing about this one.
      if (available_() < size + kLeaveBytes)
        return;
      if (stop && stop())
        return;
      void* data = nullptr;
      if (malloc_(&data, size) != hipSuccess)
        return;
      spares_.push_back({.data = data, .bytes = size, .device = device});
      held += size;
    }
  } catch (...) {
    // Fewer spares only make the next turn as slow as without them.
  }
}

std::size_t StateMemory::spare_bytes() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  std::size_t held = 0;
  for (const auto& spare : spares_)
    held += spare.bytes;
  return held;
}

}  // namespace superroc::core::hip
