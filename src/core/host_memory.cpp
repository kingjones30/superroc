#include "src/core/host_memory.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>

namespace superroc::core {
namespace {

// The value of `field` minus free CMA pages.
std::optional<std::uint64_t> WithoutFreeCma(std::string_view meminfo,
                                            std::string_view field) {
  std::optional<std::uint64_t> field_kib;
  std::uint64_t cma_free_kib = 0;
  std::istringstream lines{std::string(meminfo)};
  for (std::string line; std::getline(lines, line);) {
    std::istringstream fields(line);
    std::string key;
    std::uint64_t kib = 0;
    if (!(fields >> key >> kib))
      continue;
    if (key == field)
      field_kib = kib;
    else if (key == "CmaFree:")
      cma_free_kib = kib;
  }
  if (!field_kib)
    return std::nullopt;
  return (*field_kib > cma_free_kib ? *field_kib - cma_free_kib : 0) * 1024;
}

std::string ReadText(const char* path) {
  std::ifstream file(path);
  std::ostringstream text;
  text << file.rdbuf();
  return text.str();
}

/// Calls `visit` with the folder and the limit of every cgroup v2 memory limit
/// from the process's cgroup up to `root`. A limit can be much smaller than the
/// host's memory, and a child may say "max" beneath a limited ancestor.
template<typename Visit>
void VisitCgroupLimits(const std::filesystem::path& root,
                       std::string_view membership_text, const Visit& visit) {
  std::istringstream membership{std::string(membership_text)};
  for (std::string line; std::getline(membership, line);) {
    if (!line.starts_with("0::/"))
      continue;
    const auto relative = std::filesystem::path(line.substr(4));
    if (std::ranges::any_of(relative,
                            [](const auto& part) { return part == ".."; }))
      continue;
    for (auto path = root / relative;; path = path.parent_path()) {
      std::uint64_t limit = 0;
      if (std::ifstream(path / "memory.max") >> limit)
        visit(path, limit);
      if (path == root)
        return;
    }
  }
}

}  // namespace

std::optional<std::uint64_t> MeminfoAvailableBytes(std::string_view meminfo) {
  return WithoutFreeCma(meminfo, "MemAvailable:");
}

std::optional<std::uint64_t> MeminfoFreeBytes(std::string_view meminfo) {
  return WithoutFreeCma(meminfo, "MemFree:");
}

std::optional<std::uint64_t> MeminfoTotalBytes(std::string_view meminfo) {
  std::istringstream lines{std::string(meminfo)};
  for (std::string line; std::getline(lines, line);) {
    std::istringstream fields(line);
    std::string key;
    std::uint64_t kib = 0;
    if ((fields >> key >> kib) && key == "MemTotal:")
      return kib * 1024;
  }
  return std::nullopt;
}

std::uint64_t CgroupAvailableBytes(const std::filesystem::path& root,
                                   std::string_view membership_text,
                                   std::uint64_t host_available) {
  std::uint64_t available = host_available;
  VisitCgroupLimits(
      root, membership_text,
      [&](const std::filesystem::path& path, std::uint64_t limit) {
        std::uint64_t used = 0;
        if (!(std::ifstream(path / "memory.current") >> used))
          return;
        // memory.current includes page cache the kernel reclaims under
        // pressure. Count inactive file pages as free; the active ones may
        // still be in use, so they stay charged. Dirty and writeback pages
        // cannot be dropped until written, so they stay charged too. A
        // malformed memory.stat is ignored.
        std::ifstream stat_file(path / "memory.stat");
        std::uint64_t inactive_file = 0, unreclaimable = 0;
        bool found = false, valid = true;
        for (std::string key; stat_file >> key;) {
          std::uint64_t value = 0;
          if (!(stat_file >> value)) {
            valid = false;
            break;
          }
          if (key == "inactive_file") {
            inactive_file = value;
            found = true;
          } else if (key == "file_dirty" || key == "file_writeback") {
            unreclaimable += value;
          }
        }
        if (found && valid)
          used -= std::min(
              used, inactive_file - std::min(inactive_file, unreclaimable));
        available = std::min(available, limit > used ? limit - used : 0);
      });
  return available;
}

std::uint64_t CgroupLimitBytes(const std::filesystem::path& root,
                               std::string_view membership_text,
                               std::uint64_t host_total) {
  std::uint64_t total = host_total;
  VisitCgroupLimits(root, membership_text,
                    [&](const std::filesystem::path&, std::uint64_t limit) {
                      total = std::min(total, limit);
                    });
  return total;
}

std::uint64_t HostAvailableBytes() {
  const long pages = sysconf(_SC_AVPHYS_PAGES);
  const long page_size = sysconf(_SC_PAGESIZE);
  if (pages <= 0 || page_size <= 0)
    return 0;
  std::uint64_t available = std::uint64_t(pages) * page_size;
  if (const auto parsed = MeminfoAvailableBytes(ReadText("/proc/meminfo")))
    available = *parsed;
  return CgroupAvailableBytes("/sys/fs/cgroup", ReadText("/proc/self/cgroup"),
                              available);
}

std::optional<std::uint64_t> HostFreeBytes() {
  return MeminfoFreeBytes(ReadText("/proc/meminfo"));
}

GuestFilePages::GuestFilePages(std::vector<File> files, Options options)
    : files_(std::move(files)), options_(std::move(options)) {
  thread_ = std::thread([this] { Run(); });
}

GuestFilePages::~GuestFilePages() {
  {
    const std::lock_guard lock(mutex_);
    stop_ = true;
  }
  wake_.notify_all();
  thread_.join();
}

std::uint64_t GuestFilePages::released() const {
  const std::lock_guard lock(mutex_);
  return released_;
}

void GuestFilePages::Run() {
  for (;;) {
    // A machine that does not say what is free gets its pages back.
    const bool is_short =
        options_.free_bytes().value_or(0) < options_.low_water;
    if (is_short && !ReleasePart())
      return;
    std::unique_lock lock(mutex_);
    if (is_short ? stop_
                 : wake_.wait_for(lock, options_.period, [&] { return stop_; }))
      return;
  }
}

// Gives the next part back. False when nothing is left.
bool GuestFilePages::ReleasePart() {
  while (file_ < files_.size() && offset_ >= files_[file_].bytes) {
    ++file_;
    offset_ = 0;
  }
  if (file_ == files_.size())
    return false;
  const std::uint64_t bytes =
      std::min(options_.part, files_[file_].bytes - offset_);
#if defined(POSIX_FADV_DONTNEED)
  (void)posix_fadvise(files_[file_].descriptor, static_cast<off_t>(offset_),
                      static_cast<off_t>(bytes), POSIX_FADV_DONTNEED);
#endif
  offset_ += bytes;
  const std::lock_guard lock(mutex_);
  released_ += bytes;
  return true;
}

}  // namespace superroc::core
