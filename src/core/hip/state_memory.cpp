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
      available_(available ? std::move(available) : DeviceAvailable) {
  spares_.reserve(2 * kMostPieces);
}

StateMemory::~StateMemory() {
  Settle();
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

bool StateMemory::Fits(const Piece& piece, std::size_t bytes, int device) {
  return piece.device == device && piece.bytes >= bytes &&
         piece.bytes <= bytes + bytes / 2;
}

std::size_t StateMemory::Fitting(const std::vector<Piece>& spares,
                                 std::size_t bytes, int device) const {
  std::size_t best = spares.size();
  for (std::size_t i = 0; i < spares.size(); ++i) {
    const auto& spare = spares[i];
    if (Fits(spare, bytes, device) &&
        (best == spares.size() || spare.bytes < spares[best].bytes))
      best = i;
  }
  return best;
}

hipError_t StateMemory::Take(void** out, std::size_t bytes) noexcept {
  if (most_bytes_ == 0 || bytes < kMinBytes)
    return malloc_(out, bytes);
  try {
    std::unique_lock<std::mutex> lock(mutex_);
    const int device = CurrentDevice();
    if (wanted_.size() < kMostPieces)
      wanted_.push_back(bytes);
    auto at = Fitting(spares_, bytes, device);
    // The right piece is on its way: a second call would not be faster.
    while (at == spares_.size() && fetching_.bytes != 0 && fetching_wanted_ &&
           Fits(fetching_, bytes, device)) {
      changed_.wait(lock);
      at = Fitting(spares_, bytes, device);
    }
    if (at != spares_.size()) {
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
    // Still on the list: this call fetches it.
    if (device == missing_device_)
      if (const auto same = std::ranges::find_if(
              missing_,
              [&](std::size_t size) {
                return Fits({.bytes = Rounded(size), .device = device}, bytes,
                            device);
              });
          same != missing_.end())
        missing_.erase(same);
    const std::size_t size = Rounded(bytes);
    taken_.reserve(taken_.size() + 1);
    void* data = nullptr;
    auto error = malloc_(&data, size);
    if (error != hipSuccess && (working_ || HeldLocked() != 0)) {
      missing_.clear();
      changed_.wait(lock, [this] { return !working_; });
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
    std::unique_lock<std::mutex> lock(mutex_);
    const auto found = taken_.find(piece);
    if (found != taken_.end()) {
      auto spare = found->second;
      taken_.erase(found);
      spare.in_use = true;
      if (HeldLocked() + spare.bytes <= most_bytes_) {
        if (spares_.size() < kMostPieces) {
          spares_.push_back(spare);
          return hipSuccess;
        }
        if (worker_.joinable()) {
          dropped_.push_back(spare);
          changed_.notify_all();
          return hipSuccess;
        }
      }
    }
  } catch (...) {
    // Without room for the note the piece goes back to the driver.
  }
  return free_(piece);
}

void StateMemory::DropSpares() {
  for (const auto* pieces : {&spares_, &dropped_})
    for (const auto& piece : *pieces)
      (void)free_(piece.data);
  spares_.clear();
  dropped_.clear();
}

std::size_t StateMemory::HeldLocked() const {
  std::size_t held = freeing_ + fetching_.bytes;
  for (const auto* pieces : {&spares_, &dropped_})
    for (const auto& piece : *pieces)
      held += piece.bytes;
  return held;
}

// Notes which spares go and which sizes are to be fetched.
void StateMemory::Plan(bool room) {
  dropped_.reserve(dropped_.size() + spares_.size() + 1);
  if (!room) {
    dropped_.insert(dropped_.end(), spares_.begin(), spares_.end());
    spares_.clear();
    wanted_.clear();
    missing_.clear();
    fetching_wanted_ = false;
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
  // Pieces that are given back while others are fetched come on top.
  kept.reserve(2 * kMostPieces);
  bool fetching = false;
  for (const std::size_t bytes : sizes) {
    const auto at = Fitting(spares_, bytes, device);
    if (at != spares_.size()) {
      kept.push_back(spares_[at]);
      spares_.erase(spares_.begin() + static_cast<std::ptrdiff_t>(at));
    } else if (!fetching && fetching_.bytes != 0 &&
               Fits(fetching_, bytes, device)) {
      fetching = true;
    } else {
      missing.push_back(bytes);
    }
  }
  fetching_wanted_ = fetching;
  dropped_.insert(dropped_.end(), spares_.begin(), spares_.end());
  spares_ = std::move(kept);
  missing_ = std::move(missing);
  missing_device_ = device;
}

// One thread at a time. The lock is open during each call of the driver.
void StateMemory::Work(std::unique_lock<std::mutex>& lock,
                       const std::function<bool()>& stop) noexcept {
  working_ = true;
  while (!dropped_.empty() || !missing_.empty()) {
    if (!dropped_.empty()) {
      const Piece piece = dropped_.back();
      dropped_.pop_back();
      freeing_ = piece.bytes;
      lock.unlock();
      (void)free_(piece.data);
      lock.lock();
      freeing_ = 0;
      continue;
    }
    const std::size_t size = Rounded(missing_.front());
    missing_.erase(missing_.begin());
    if (HeldLocked() + size > most_bytes_ ||
        spares_.size() == spares_.capacity())
      continue;
    fetching_ = {.data = nullptr, .bytes = size, .device = missing_device_};
    fetching_wanted_ = true;
    lock.unlock();
    void* data = nullptr;
    bool fetched = false;
    try {
      if (CurrentDevice() != fetching_.device)
        (void)hipSetDevice(fetching_.device);
      // On a card of its own the host's memory says nothing about this one.
      fetched = available_() >= size + kLeaveBytes && !(stop && stop()) &&
                malloc_(&data, size) == hipSuccess;
    } catch (...) {
      // Fewer spares only make the next turn as slow as without them.
    }
    lock.lock();
    fetching_.data = data;
    const Piece piece = std::exchange(fetching_, {});
    if (!fetched)
      missing_.clear();
    else if (fetching_wanted_)
      spares_.push_back(piece);
    else
      dropped_.push_back(piece);
    changed_.notify_all();
  }
  working_ = false;
  changed_.notify_all();
}

void StateMemory::Refill(bool room,
                         const std::function<bool()>& stop) noexcept {
  if (most_bytes_ == 0)
    return;
  try {
    std::unique_lock<std::mutex> lock(mutex_);
    Plan(room);
    changed_.wait(lock, [this] { return !working_; });
    Work(lock, stop);
  } catch (...) {
    // Fewer spares only make the next turn as slow as without them.
  }
}

void StateMemory::RefillLater(bool room,
                              const std::function<bool()>& stop) noexcept {
  if (most_bytes_ == 0)
    return;
  try {
    const bool waiting = stop && stop();
    std::unique_lock<std::mutex> lock(mutex_);
    Plan(room);
    if (waiting)
      missing_.clear();
    if (!dropped_.empty() || !missing_.empty())
      WakeWorker(lock);
  } catch (...) {
    // Fewer spares only make the next turn as slow as without them.
  }
}

void StateMemory::WakeWorker(std::unique_lock<std::mutex>& lock) noexcept {
  if (!worker_.joinable()) {
    try {
      worker_ = std::jthread([this](const std::stop_token& end) {
        std::unique_lock<std::mutex> own(mutex_);
        while (changed_.wait(own, end, [this] {
          return !working_ && (!dropped_.empty() || !missing_.empty());
        }))
          Work(own, {});
      });
    } catch (...) {
      // No thread to be had: the caller makes the calls itself.
      changed_.wait(lock, [this] { return !working_; });
      Work(lock, {});
      return;
    }
  }
  changed_.notify_all();
}

void StateMemory::Settle() noexcept {
  std::jthread worker;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    missing_.clear();
    worker = std::move(worker_);
  }
  // The end of `worker` asks it to stop and waits for it.
}

std::size_t StateMemory::spare_bytes() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  std::size_t held = 0;
  for (const auto& spare : spares_)
    held += spare.bytes;
  return held;
}

}  // namespace superroc::core::hip
