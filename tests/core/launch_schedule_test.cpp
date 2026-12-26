#include "src/core/hip/launch_schedule.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>

namespace {

using superroc::hip::LaunchNeeds;
using superroc::hip::ScheduleLaunches;

int failures = 0;

void Check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

bool Conflict(const LaunchNeeds& a, const LaunchNeeds& b) {
  if (a.unknown || b.unknown)
    return true;
  for (const auto& x : a.accesses)
    for (const auto& y : b.accesses)
      if (x.region == y.region && (x.writes || y.writes))
        return true;
  return false;
}

/// Whether the caller said that launch `i` and the one before it are
/// independent. In a run of such notes every second one is used.
bool Paired(const std::vector<LaunchNeeds>& launches, std::size_t i) {
  bool taken = false;
  for (std::size_t k = 1; k <= i; ++k)
    taken = !taken && launches[k].beside_previous && !launches[k].unknown &&
            !launches[k - 1].unknown;
  return taken;
}

/// The definition: one more than the latest group of any launch it depends on.
std::vector<std::size_t> Reference(const std::vector<LaunchNeeds>& launches) {
  std::vector<std::size_t> group(launches.size(), 0);
  for (std::size_t i = 0; i < launches.size(); ++i)
    for (std::size_t j = 0; j < i; ++j)
      if (Conflict(launches[j], launches[i]) &&
          !(j + 1 == i && Paired(launches, i)))
        group[i] = std::max(group[i], group[j] + 1);
  return group;
}

void Named() {
  Check(ScheduleLaunches({}).empty(), "no launches");
  // Two readers of one row, then a reader of both results.
  const std::vector<LaunchNeeds> fork = {{{{1, true}}},
                                         {{{1, false}, {2, true}}},
                                         {{{1, false}, {3, true}}},
                                         {{{2, false}, {3, false}, {4, true}}}};
  Check(ScheduleLaunches(fork) == std::vector<std::size_t>{0, 1, 1, 2},
        "independent readers share a group");
  const std::vector<LaunchNeeds> overwrite = {{{{1, false}}}, {{{1, true}}}};
  Check(ScheduleLaunches(overwrite) == std::vector<std::size_t>{0, 1},
        "a write waits for an earlier read");
  std::vector<LaunchNeeds> arena = {
      {{{9, true}}}, {{{1, true}, {9, false}}}, {{{1, true}, {9, false}}}};
  Check(ScheduleLaunches(arena) == std::vector<std::size_t>{0, 1, 2},
        "two writers of one region run in order");
  arena[2].beside_previous = true;
  Check(ScheduleLaunches(arena) == std::vector<std::size_t>{0, 1, 1},
        "unless their author says they are independent");
  arena.push_back({{{1, false}}});
  Check(ScheduleLaunches(arena).back() == 2, "a reader waits for both");
  std::vector<LaunchNeeds> unknown = {{{{1, true}}}, {}, {{{2, true}}}};
  unknown[1].unknown = true;
  unknown[2].beside_previous = true;
  Check(ScheduleLaunches(unknown) == std::vector<std::size_t>{0, 1, 2},
        "an unknown launch runs alone");
}

void Random() {
  std::mt19937 random(7);
  for (int round = 0; round < 4000 && failures == 0; ++round) {
    std::vector<LaunchNeeds> launches(1 + random() % 24);
    const auto regions = 1 + random() % 8;
    for (auto& launch : launches) {
      for (auto n = random() % 5; n > 0; --n)
        launch.accesses.push_back({random() % regions, random() % 3 == 0});
      launch.unknown = random() % 16 == 0;
      launch.beside_previous = random() % 6 == 0;
    }
    launches[0].beside_previous = false;
    Check(ScheduleLaunches(launches) == Reference(launches),
          "a random pass matches the definition");
  }
}

}  // namespace

int main() {
  Named();
  Random();
  if (failures == 0)
    std::puts("launch_schedule_test: ok");
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
