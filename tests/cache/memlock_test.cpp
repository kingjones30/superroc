// The server raises its soft locked-memory limit to what the GPU queues' save
// areas need, never above the hard limit and never down. Process-local limits
// only: no privilege needed, nothing outlives the test process.
#include "src/core/diagnostics/gpu_queues.h"

#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

namespace diagnostics = superroc::diagnostics;

namespace {

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

constexpr std::uint64_t kMiB = 1ULL << 20;

void SetLimit(std::uint64_t soft, std::uint64_t hard) {
  const rlimit limit{static_cast<rlim_t>(soft), static_cast<rlim_t>(hard)};
  Expect(setrlimit(RLIMIT_MEMLOCK, &limit) == 0, "setrlimit");
}

rlimit Current() {
  rlimit limit{};
  Expect(getrlimit(RLIMIT_MEMLOCK, &limit) == 0, "getrlimit");
  return limit;
}

void WriteNode(const std::filesystem::path& nodes, int id,
               const std::string& properties) {
  const auto dir = nodes / std::to_string(id);
  std::filesystem::create_directories(dir);
  std::ofstream(dir / "properties") << properties;
}

void SaveAreaFromTopology() {
  const auto root = std::filesystem::temp_directory_path() /
                    ("superroc-memlock-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  // No topology: the measured gfx1151 value.
  Expect(diagnostics::QueueSaveAreaBytes(root) == 19'226'624,
         "fallback save area");
  const auto nodes = root / "class" / "kfd" / "kfd" / "topology" / "nodes";
  // Node 0 is the CPU (zero save area); node 1 the GPU, as KFD lists them.
  WriteNode(nodes, 0, "cpu_cores_count 32\nsimd_count 0\ncwsr_size 0\n");
  WriteNode(nodes, 1,
            "simd_count 80\nmax_waves_per_simd 16\ncwsr_size 19185664\n"
            "ctl_stack_size 16384\n");
  Expect(diagnostics::QueueSaveAreaBytes(root) == 19'185'664 + 40'960,
         "gfx1151 save area from the topology");
  // The debugger area is rounded up to whole pages.
  WriteNode(nodes, 1, "simd_count 10\nmax_waves_per_simd 10\ncwsr_size 8192\n");
  Expect(diagnostics::QueueSaveAreaBytes(root) == 8192 + 4096,
         "debugger area rounded to a page");
  std::filesystem::remove_all(root);
}

void NeedFitsSixtyFourMiB() {
  const auto need = diagnostics::MemlockNeedBytes(3, 19'226'624);
  Expect(need == 3 * 19'226'624ULL + 8 * kMiB, "need = queues x area + margin");
  Expect(need <= 64 * kMiB, "a text model's three queues fit in 64 MiB");
}

void RaiseSoftLimit() {
  const rlimit saved = Current();
  const std::uint64_t hard =
      saved.rlim_max == RLIM_INFINITY ? UINT64_MAX : saved.rlim_max;
  if (hard >= 128 * kMiB) {
    // Raised to the need, below a larger hard limit.
    SetLimit(1 * kMiB, 128 * kMiB);
    auto raise = diagnostics::RaiseMemlockSoftLimit(64 * kMiB);
    Expect(!raise.failed && raise.raised && !raise.capped, "raised");
    Expect(raise.before == 1 * kMiB && raise.after == 64 * kMiB,
           "before / after");
    Expect(raise.hard == 128 * kMiB, "hard reported");
    Expect(Current().rlim_cur == 64 * kMiB, "soft limit is the need");
    Expect(Current().rlim_max == 128 * kMiB, "hard limit untouched");
    const auto line = diagnostics::DescribeMemlockRaise(raise, 3);
    Expect(line.find("action=raised before_bytes=1048576 "
                     "after_bytes=67108864") != std::string::npos,
           "log line names before and after: " + line);
    Expect(line.find("queues=3") != std::string::npos, "log line queues");
    // Never lowered.
    raise = diagnostics::RaiseMemlockSoftLimit(32 * kMiB);
    Expect(!raise.raised && raise.after == 64 * kMiB, "kept when enough");
    Expect(Current().rlim_cur == 64 * kMiB, "soft limit not lowered");
  } else {
    std::puts("SKIP: raise below a larger hard limit (hard limit < 128 MiB)");
  }
  // Capped at a hard limit below the need. Lowering the hard limit cannot be
  // undone without privilege, so these cases come last.
  const std::uint64_t small_hard = std::min<std::uint64_t>(hard, 16 * kMiB);
  SetLimit(small_hard / 4, small_hard);
  auto raise = diagnostics::RaiseMemlockSoftLimit(64 * kMiB);
  Expect(!raise.failed && raise.capped, "capped");
  Expect(raise.after == small_hard && Current().rlim_cur == small_hard,
         "soft limit raised to the hard limit");
  Expect(diagnostics::DescribeMemlockRaise(raise, 3).find(
             "64 MiB covers a text model's three queues") != std::string::npos,
         "capped line names the measured need");
  // Soft already at the hard limit: nothing to do.
  raise = diagnostics::RaiseMemlockSoftLimit(64 * kMiB);
  Expect(!raise.failed && !raise.raised && raise.capped, "kept at hard");
  // Unlimited soft and hard (when the test may set them): kept.
  if (saved.rlim_max == RLIM_INFINITY && geteuid() == 0) {
    SetLimit(UINT64_MAX, UINT64_MAX);
    raise = diagnostics::RaiseMemlockSoftLimit(64 * kMiB);
    Expect(!raise.raised && raise.before == UINT64_MAX, "unlimited kept");
    Expect(diagnostics::DescribeMemlockRaise(raise, 3).find(
               "before_bytes=unlimited") != std::string::npos,
           "unlimited rendered");
  }
}

}  // namespace

int main() {
  SaveAreaFromTopology();
  NeedFitsSixtyFourMiB();
  RaiseSoftLimit();
  std::puts("memlock_test: ok");
  return 0;
}
