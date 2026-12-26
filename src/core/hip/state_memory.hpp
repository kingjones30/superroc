#ifndef SUPERROC_CORE_HIP_STATE_MEMORY_HPP_
#define SUPERROC_CORE_HIP_STATE_MEMORY_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace superroc::core::hip {

/// Device memory for the saved states of conversations.
///
/// A turn saves two or three states of 100 MB to 1 GB. The driver clears every
/// page it hands out, about 50 us for a MB, four times what the copy into it
/// takes. This keeps a spare piece for each one the last turn took. Refill()
/// fetches them while nobody waits, and a state that goes leaves its pieces
/// here instead of with the driver. Safe from several threads.
class StateMemory {
public:
  /// Smaller pieces go to the driver and back.
  static constexpr std::size_t kMinBytes = std::size_t{8} << 20;
  /// Refill leaves this much of the device's memory to everything else.
  static constexpr std::size_t kLeaveBytes = std::size_t{2} << 30;
  /// More pieces of one turn are not kept ready.
  static constexpr std::size_t kMostPieces = 6;

  using Malloc = std::function<hipError_t(void**, std::size_t)>;
  using Free = std::function<hipError_t(void*)>;
  using Sync = std::function<hipError_t()>;
  using Available = std::function<std::size_t()>;

  /// `most_bytes` bounds the spare pieces together; 0 keeps none.
  explicit StateMemory(std::size_t most_bytes, Malloc malloc = {},
                       Free free = {}, Sync sync = {},
                       Available available = {});
  ~StateMemory();
  StateMemory(const StateMemory&) = delete;
  StateMemory& operator=(const StateMemory&) = delete;

  /// The one the engines share. SUPERROC_STATE_SPARE_MB sets its size: 3072
  /// by default, 0 turns it off.
  [[nodiscard]] static StateMemory& Shared();

  /// Like hipMalloc. The piece may be up to half larger than asked for.
  [[nodiscard]] hipError_t Take(void** out, std::size_t bytes) noexcept;

  /// Like hipFree, also for memory that did not come from here. The device may
  /// still read the piece: the next Take of it waits for the device.
  hipError_t Give(void* piece) noexcept;

  /// Gets a spare piece ready for each one taken since the last call and
  /// frees the spares that fit none of them. Without `room` all spares go.
  /// Ends early when `stop` says so.
  void Refill(bool room, const std::function<bool()>& stop = {}) noexcept;

  [[nodiscard]] std::size_t spare_bytes() const;

private:
  struct Piece {
    void* data{nullptr};
    std::size_t bytes{0};
    int device{0};
    bool in_use{false};
  };

  /// The size to ask the driver for: turns differ by a few rows, and the next
  /// one should fit the same piece.
  [[nodiscard]] static std::size_t Rounded(std::size_t bytes) noexcept;
  /// The smallest spare for `bytes` that does not waste more than half of it.
  [[nodiscard]] std::size_t Fitting(const std::vector<Piece>& spares,
                                    std::size_t bytes, int device) const;
  void DropSpares();

  const std::size_t most_bytes_;
  const Malloc malloc_;
  const Free free_;
  const Sync sync_;
  const Available available_;
  mutable std::mutex mutex_;
  std::unordered_map<void*, Piece> taken_;
  std::vector<Piece> spares_;
  std::vector<std::size_t> wanted_;
};

}  // namespace superroc::core::hip

#endif  // SUPERROC_CORE_HIP_STATE_MEMORY_HPP_
