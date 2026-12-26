#ifndef SUPERROC_CORE_HOST_MEMORY_HPP_
#define SUPERROC_CORE_HOST_MEMORY_HPP_

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>
#include <vector>

namespace superroc::core {

/// MemAvailable from /proc/meminfo text minus CmaFree, in bytes. Free CMA
/// pages count as available but only hold movable pages, not GPU
/// allocations; the kernel's KHO scratch area can make that several GiB.
/// Nullopt when MemAvailable is missing.
[[nodiscard]] std::optional<std::uint64_t> MeminfoAvailableBytes(
    std::string_view meminfo);
/// MemFree from /proc/meminfo text minus CmaFree, in bytes: what a program
/// gets without waiting for the kernel to take pages back.
[[nodiscard]] std::optional<std::uint64_t> MeminfoFreeBytes(
    std::string_view meminfo);
/// MemTotal from /proc/meminfo text, in bytes. Nullopt when missing.
[[nodiscard]] std::optional<std::uint64_t> MeminfoTotalBytes(
    std::string_view meminfo);
/// `host_available` bounded by every cgroup v2 memory limit from the process's
/// cgroup (named in `membership_text`, the /proc/self/cgroup contents) up to
/// `root`. Inactive file pages in memory.stat are reclaimable page cache and
/// are not counted as used; without that line, memory.current is used as is.
[[nodiscard]] std::uint64_t CgroupAvailableBytes(
    const std::filesystem::path& root, std::string_view membership_text,
    std::uint64_t host_available);
/// `host_total` bounded by the same limits: the memory the process may ever
/// use.
[[nodiscard]] std::uint64_t CgroupLimitBytes(const std::filesystem::path& root,
                                             std::string_view membership_text,
                                             std::uint64_t host_total);
/// Host RAM still available, after cgroup limits. Unified-memory device
/// allocations draw from the same RAM, so HIP's device capacity is not used.
[[nodiscard]] std::uint64_t HostAvailableBytes();
/// MeminfoFreeBytes of this machine. Nullopt when it cannot be read.
[[nodiscard]] std::optional<std::uint64_t> HostFreeBytes();

/// The pages of a model file that its loader left in the page cache for the
/// next start. They are guests there: whenever less than `low_water` bytes are
/// free, a thread gives the next part of them back, so that a prompt cache
/// that grows does not wait for the kernel to take them. What is left when the
/// model goes stays in the cache.
class GuestFilePages {
public:
  /// `descriptor` stays open as long as this object lives.
  struct File {
    int descriptor;
    std::uint64_t bytes;
  };
  struct Options {
    std::uint64_t low_water{std::uint64_t{8} << 30};
    std::uint64_t part{std::uint64_t{1} << 30};
    std::chrono::milliseconds period{250};
    std::function<std::optional<std::uint64_t>()> free_bytes{HostFreeBytes};
  };

  GuestFilePages(std::vector<File> files, Options options);
  explicit GuestFilePages(std::vector<File> files)
      : GuestFilePages(std::move(files), Options{}) {}
  GuestFilePages(const GuestFilePages&) = delete;
  GuestFilePages& operator=(const GuestFilePages&) = delete;
  ~GuestFilePages();

  /// The bytes of the files given back so far.
  [[nodiscard]] std::uint64_t released() const;

private:
  void Run();
  bool ReleasePart();

  std::vector<File> files_;
  Options options_;
  std::size_t file_{0};
  std::uint64_t offset_{0};
  mutable std::mutex mutex_;
  std::condition_variable wake_;
  bool stop_{false};
  std::uint64_t released_{0};
  std::thread thread_;
};

}  // namespace superroc::core

#endif  // SUPERROC_CORE_HOST_MEMORY_HPP_
