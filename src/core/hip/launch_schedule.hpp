#ifndef SUPERROC_CORE_HIP_LAUNCH_SCHEDULE_HPP_
#define SUPERROC_CORE_HIP_LAUNCH_SCHEDULE_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace superroc::hip {

/// One memory region a launch touches.
struct LaunchAccess {
  std::uintptr_t region;
  bool writes;
  std::uintptr_t address{0};  // inside the region, for traces
};

/// What the order of a launch depends on.
struct LaunchNeeds {
  std::vector<LaunchAccess> accesses;
  /// It touches memory nobody could name: everything waits for it, and it
  /// waits for everything.
  bool unknown{false};
  /// Its author states that it needs nothing from the launch right before it
  /// and writes nothing that launch touches, though both use one region.
  bool beside_previous{false};
};

/// Puts each launch in the earliest group after every launch it depends on.
/// Groups run one after another; the launches of one group may overlap. Two
/// launches depend on each other when one writes a region the other touches.
inline std::vector<std::size_t> ScheduleLaunches(
    std::span<const LaunchNeeds> launches) {
  // First group that may read, and first that may write, each region.
  struct Free {
    std::size_t read{0};
    std::size_t write{0};
  };
  std::unordered_map<std::uintptr_t, Free> regions;
  std::vector<std::size_t> group(launches.size(), 0);
  std::size_t floor = 0;   // the group after the last unknown launch
  std::size_t groups = 0;  // groups in use
  const auto earliest = [&](const LaunchNeeds& launch) {
    if (launch.unknown)
      return groups;
    std::size_t at = floor;
    for (const auto& access : launch.accesses) {
      const auto found = regions.find(access.region);
      if (found != regions.end())
        at = std::max(at,
                      access.writes ? found->second.write : found->second.read);
    }
    return at;
  };
  const auto place = [&](std::size_t i) {
    const auto& launch = launches[i];
    groups = std::max(groups, group[i] + 1);
    if (launch.unknown)
      floor = groups;
    for (const auto& access : launch.accesses) {
      auto& free = regions[access.region];
      free.write = std::max(free.write, group[i] + 1);
      if (access.writes)
        free.read = std::max(free.read, group[i] + 1);
    }
  };
  for (std::size_t i = 0; i < launches.size(); ++i) {
    group[i] = earliest(launches[i]);
    // A launch stated to be independent of this one is placed before this one
    // claims its regions. The statement covers neighbors only.
    const bool pair = i + 1 < launches.size() &&
                      launches[i + 1].beside_previous && !launches[i].unknown &&
                      !launches[i + 1].unknown;
    if (pair)
      group[i + 1] = earliest(launches[i + 1]);
    place(i);
    if (pair)
      place(++i);
  }
  return group;
}

}  // namespace superroc::hip

#endif  // SUPERROC_CORE_HIP_LAUNCH_SCHEDULE_HPP_
