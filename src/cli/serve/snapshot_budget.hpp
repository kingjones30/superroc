#ifndef SUPERROC_SERVER_SNAPSHOT_BUDGET_HPP_
#define SUPERROC_SERVER_SNAPSHOT_BUDGET_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace superroc::server {

/// How much host memory saved conversations may take. Nothing here reads the
/// machine or knows a model: the callers pass sizes and the free memory.

/// RAM always left to the OS and other processes, whatever the options say.
inline constexpr std::uint64_t kHostSnapshotHeadroomBytes = std::uint64_t{4}
                                                            << 30;
/// What the cache of every model keeps on a machine with little free memory,
/// or one conversation of kShortConversationTokens when that is larger.
inline constexpr std::size_t kSnapshotMinimumBytes = 501'531'648;
inline constexpr std::uint32_t kShortConversationTokens = 8192;

/// The minimum of an automatic floor. A runner may want another one than the
/// default, not nothing: zero in `wanted_bytes` stands for the default.
[[nodiscard]] constexpr std::size_t SnapshotMinimumBytes(
    std::size_t short_conversation_bytes, std::size_t wanted_bytes = 0) {
  return wanted_bytes != 0
             ? wanted_bytes
             : std::max(kSnapshotMinimumBytes, short_conversation_bytes);
}

/// The host memory that saved conversations leave alone.
struct SnapshotFloor {
  /// Stays free on the machine.
  std::size_t bytes{0};
  /// Saved conversations may hold this much although it reaches below `bytes`,
  /// as long as kHostSnapshotHeadroomBytes stay free: a small or busy machine
  /// keeps some of them instead of none.
  std::size_t minimum{0};
  /// The copies are ordinary heap memory, which the memory limit of a container
  /// covers. GPU allocations are not covered by it.
  bool heap_copies{false};
  /// Stays free of that limit, when it is less than `bytes`.
  std::optional<std::size_t> container_bytes;
};

/// Host memory that is free now.
struct FreeHostMemory {
  constexpr FreeHostMemory(  // NOLINT(google-explicit-constructor)
      std::uint64_t on_machine,
      std::optional<std::uint64_t> in_container = std::nullopt)
      : machine(on_machine), container(in_container) {}

  /// What a heap copy could take without any floor.
  [[nodiscard]] constexpr std::uint64_t Usable() const {
    return std::min(machine, container.value_or(machine));
  }

  std::uint64_t machine;
  /// What the memory limit of a container still allows. A limit does not make
  /// that much free: the machine can have less left.
  std::optional<std::uint64_t> container;
};

/// The floor for a copy that is made for the disk alone. A copy on the heap is
/// free again when it is written, and the staging limit bounds those that wait,
/// so it only has to leave kHostSnapshotHeadroomBytes free. Without it a long
/// conversation that finds no room in the cache would be saved nowhere.
[[nodiscard]] constexpr SnapshotFloor DiskCopyFloor(SnapshotFloor floor) {
  if (!floor.heap_copies)
    return floor;
  const auto last = [](std::size_t bytes) {
    return static_cast<std::size_t>(
        std::min<std::uint64_t>(bytes, kHostSnapshotHeadroomBytes));
  };
  SnapshotFloor copy{.bytes = last(floor.bytes), .heap_copies = true};
  if (floor.container_bytes.has_value())
    copy.container_bytes = last(*floor.container_bytes);
  return copy;
}

/// Bytes that saved conversations may take on top of the `retained` ones they
/// hold, with `available` host memory free; negative when they have to give
/// some back. In a container the machine and the container's limit each keep
/// their own floor, and the smaller room counts.
[[nodiscard]] constexpr std::int64_t SnapshotRoom(FreeHostMemory available,
                                                  SnapshotFloor floor,
                                                  std::size_t retained) {
  const auto minus = [](std::uint64_t left, std::uint64_t right) {
    constexpr auto most =
        static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    return left >= right
               ? static_cast<std::int64_t>(std::min(left - right, most))
               : -static_cast<std::int64_t>(std::min(right - left, most));
  };
  const auto room = [&](std::uint64_t free, std::size_t keep) {
    const auto above = minus(free, keep);
    if (floor.minimum == 0)
      return above;
    return std::max(above, std::min(minus(floor.minimum, retained),
                                    minus(free, kHostSnapshotHeadroomBytes)));
  };
  const auto machine = room(available.machine, floor.bytes);
  if (!available.container.has_value())
    return machine;
  return std::min(machine, room(*available.container,
                                floor.container_bytes.value_or(floor.bytes)));
}

/// How much of a cache of saved conversations can be used at a moment.
struct SnapshotCacheUse {
  std::size_t usable_bytes{0};
  /// Conversations of the whole context that fit.
  std::size_t conversations{0};
  /// The floor leaves less than its minimum, which holds instead.
  bool below_floor{false};
};

/// `conversation_bytes` is the size of one that fills the context,
/// `capacity_bytes` the budget (--cache-ram-bytes, or the automatic one),
/// `available` the free host memory. Without a floor the free memory does not
/// count.
[[nodiscard]] constexpr SnapshotCacheUse MeasureSnapshotCache(
    std::size_t conversation_bytes, std::size_t capacity_bytes,
    std::optional<SnapshotFloor> floor,
    std::optional<FreeHostMemory> available) {
  SnapshotCacheUse use{.usable_bytes = capacity_bytes};
  if (floor.has_value() && available.has_value()) {
    const auto room = SnapshotRoom(*available, *floor, 0);
    use.usable_bytes = static_cast<std::size_t>(std::min<std::uint64_t>(
        capacity_bytes,
        static_cast<std::uint64_t>(std::max<std::int64_t>(room, 0))));
    auto alone = *floor;
    alone.minimum = 0;
    use.below_floor = room > SnapshotRoom(*available, alone, 0);
  }
  use.conversations =
      conversation_bytes == 0 ? 0 : use.usable_bytes / conversation_bytes;
  return use;
}

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_SNAPSHOT_BUDGET_HPP_
