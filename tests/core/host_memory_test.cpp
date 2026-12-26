// GuestFilePages: a model file's pages stay cached while memory is free and go
// back a part at a time when it gets short.

#include "src/core/host_memory.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

using superroc::core::GuestFilePages;
using namespace std::chrono_literals;

constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;

int failures = 0;

void Expect(bool value, const char* what) {
  if (!value) {
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
  }
}

/// Waits up to ten seconds for `done`.
template<class Done>
bool Within(Done done) {
  for (int i = 0; i < 2000 && !done(); ++i)
    std::this_thread::sleep_for(5ms);
  return done();
}

/// A file of `bytes` whose pages are clean and in the page cache.
class CachedFile {
public:
  explicit CachedFile(std::uint64_t bytes) : bytes_(bytes) {
    std::string path = "host_memory_test_XXXXXX";
    descriptor_ = ::mkstemp(path.data());
    if (descriptor_ < 0)
      std::abort();
    ::unlink(path.c_str());
    const std::vector<char> data(kMiB, 'x');
    for (std::uint64_t at = 0; at < bytes; at += data.size())
      if (::write(descriptor_, data.data(), data.size()) !=
          static_cast<ssize_t>(data.size()))
        std::abort();
    if (::fsync(descriptor_) != 0)
      std::abort();
  }
  ~CachedFile() { ::close(descriptor_); }

  [[nodiscard]] GuestFilePages::File file() const {
    return {descriptor_, bytes_};
  }

#if defined(__linux__)
  /// How much of [begin, end) is in the page cache.
  [[nodiscard]] std::uint64_t Cached(std::uint64_t begin,
                                     std::uint64_t end) const {
    void* map = ::mmap(nullptr, bytes_, PROT_READ, MAP_SHARED, descriptor_, 0);
    if (map == MAP_FAILED)
      std::abort();
    const auto page = static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));
    std::vector<unsigned char> in(bytes_ / page);
    if (::mincore(map, bytes_, in.data()) != 0)
      std::abort();
    ::munmap(map, bytes_);
    std::uint64_t cached = 0;
    for (auto p = begin / page; p < end / page; ++p)
      cached += (in[p] & 1) != 0 ? page : 0;
    return cached;
  }
#endif

private:
  std::uint64_t bytes_;
  int descriptor_{-1};
};

/// Memory that is short for the next `looks` looks, and plenty otherwise.
class Memory {
public:
  void ShortFor(int looks) { short_ = looks; }
  [[nodiscard]] int looks() const { return looks_; }
  std::optional<std::uint64_t> Free() {
    ++looks_;
    int left = short_;
    while (left > 0 && !short_.compare_exchange_weak(left, left - 1)) {
    }
    return left > 0 ? 0 : 100 * kMiB;
  }

private:
  std::atomic<int> short_{0}, looks_{0};
};

void TestPagesGiveWay() {
  const CachedFile first(8 * kMiB), second(5 * kMiB);
  Memory memory;
  GuestFilePages guest({first.file(), second.file()},
                       {.low_water = 50 * kMiB,
                        .part = 2 * kMiB,
                        .period = 1ms,
                        .free_bytes = [&] { return memory.Free(); }});
  const auto looked = [&] {
    const int then = memory.looks();
    return Within([&] { return memory.looks() > then + 5; });
  };
  Expect(looked() && guest.released() == 0,
         "nothing is given back while memory is free");
#if defined(__linux__)
  // Some file systems (tmpfs) keep their pages whatever the advice.
  const bool cached = first.Cached(0, 8 * kMiB) == 8 * kMiB;
  if (!cached)
    std::puts("host_memory_test: no page cache here, contents not checked");
#endif

  memory.ShortFor(2);
  Expect(Within([&] { return guest.released() == 4 * kMiB; }) && looked() &&
             guest.released() == 4 * kMiB,
         "one part goes for every look that finds memory short");
#if defined(__linux__)
  if (cached) {
    Expect(first.Cached(0, 4 * kMiB) == 0,
           "the parts given back have left the page cache");
    Expect(first.Cached(4 * kMiB, 8 * kMiB) == 4 * kMiB &&
               second.Cached(0, 5 * kMiB) == 5 * kMiB,
           "the rest stays there");
  }
#endif

  memory.ShortFor(1000);
  Expect(Within([&] { return guest.released() == 13 * kMiB; }),
         "all of both files goes when memory stays short");
#if defined(__linux__)
  if (cached) {
    Expect(first.Cached(0, 8 * kMiB) == 0 && second.Cached(0, 5 * kMiB) == 0,
           "nothing of the files is left in the page cache");
  }
#endif
}

void TestStops() {
  const CachedFile file(2 * kMiB);
  const auto start = std::chrono::steady_clock::now();
  {
    GuestFilePages guest({file.file()},
                         {.low_water = 1, .period = 1h, .free_bytes = [] {
                            return std::optional<std::uint64_t>(kMiB);
                          }});
    std::this_thread::sleep_for(20ms);
  }
  Expect(std::chrono::steady_clock::now() - start < 10s,
         "it ends at once when the model goes");
}

void TestUnreadable() {
  const CachedFile file(4 * kMiB);
  GuestFilePages guest(
      {file.file()},
      {.low_water = 1, .part = kMiB, .period = 1ms, .free_bytes = [] {
         return std::optional<std::uint64_t>();
       }});
  Expect(Within([&] { return guest.released() == 4 * kMiB; }),
         "a machine that does not say what is free gets its pages back");
}

void TestMeminfo() {
  using superroc::core::MeminfoFreeBytes;
  Expect(MeminfoFreeBytes("MemTotal: 9000 kB\nMemFree: 5000 kB\n"
                          "MemAvailable: 8000 kB\nCmaFree: 1000 kB\n") ==
             std::uint64_t{4000} * 1024,
         "free memory without the free CMA pages");
  Expect(!MeminfoFreeBytes("MemAvailable: 8000 kB\n"), "no MemFree line");
}

}  // namespace

int main() {
  TestPagesGiveWay();
  TestStops();
  TestUnreadable();
  TestMeminfo();
  if (failures == 0)
    std::puts("host_memory_test: ok");
  return failures == 0 ? 0 : 1;
}
