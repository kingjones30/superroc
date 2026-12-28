#include "src/cli/serve/cache_disk_auto.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace superroc::server {
namespace {

/// The automatic budget always leaves this much free: a tenth of the
/// filesystem, at least 10 GiB and at most 32 GiB (a large disk that is mostly
/// full of models still has room for an 8 GiB cache).
constexpr std::uint64_t kAutoFloorBytes = std::uint64_t{10} << 30;
constexpr std::uint64_t kAutoFloorCapBytes = std::uint64_t{32} << 30;
/// Below this the tier would fill the disk for no useful prefix: stay in RAM.
constexpr std::uint64_t kAutoMinimumBytes = std::uint64_t{1} << 30;

/// Every character outside this set becomes '_' in the directory name.
bool ModelIdCharOk(char c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
         (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
}

std::string SanitizeModelId(const std::string& model_id) {
  if (model_id.empty() || model_id == "." || model_id == "..") {
    return "model";
  }
  std::string clean;
  clean.reserve(model_id.size());
  for (const char c : model_id) {
    clean.push_back(ModelIdCharOk(c) ? c : '_');
  }
  return clean;
}

constexpr const char* kInUseName = ".in-use";

/// An open descriptor that holds the lock, or -1 with the reason in errno.
int LockFile(const std::string& path, int flags, int operation) {
  const int descriptor = ::open(
      path.c_str(), flags | O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
  if (descriptor < 0)
    return -1;
  int result = 0;
  do {
    result = ::flock(descriptor, operation);
  } while (result != 0 && errno == EINTR);
  if (result == 0)
    return descriptor;
  const int reason = errno;
  ::close(descriptor);
  errno = reason;
  return -1;
}

/// Closes the lock at the end of the scope.
struct HeldLock {
  explicit HeldLock(int lock) : descriptor(lock) {}
  ~HeldLock() {
    if (descriptor >= 0)
      ::close(descriptor);
  }
  HeldLock(const HeldLock&) = delete;
  HeldLock& operator=(const HeldLock&) = delete;
  int descriptor;
};

bool IsHexBin(std::string_view name) {
  return name.size() == 36 && name.ends_with(".bin") &&
         name.find_first_not_of("0123456789abcdef") == 32;
}

/// Whether the cache writes a file of this name: whole snapshots
/// (`<key>.kvc`, or `<key>.kvs` with the packs `<id>.kvp` that hold its rows;
/// `.tmp-<suffix>` until they are complete) in the directory,
/// or pieces (`v<n>/{manifests,chunks,private,tmp}/<32 hex digits>.bin`).
bool IsCacheFile(const std::filesystem::path& relative) {
  std::vector<std::string> parts;
  for (const auto& part : relative)
    parts.push_back(part.string());
  if (parts.size() == 1)
    return parts[0].ends_with(".kvc") || parts[0].ends_with(".kvs") ||
           parts[0].ends_with(".kvp") || parts[0].starts_with(".tmp-");
  if (parts.size() != 3 || parts[0].size() < 2 || parts[0][0] != 'v' ||
      parts[0].find_first_not_of("0123456789", 1) != std::string::npos)
    return false;
  return (parts[1] == "manifests" || parts[1] == "chunks" ||
          parts[1] == "private" || parts[1] == "tmp") &&
         IsHexBin(parts[2]);
}

struct CacheFiles {
  /// The manifests and `.kvs` files come first: without the file that names it
  /// a piece is only an orphan, so stopping half way leaves nothing that looks
  /// complete.
  std::vector<std::filesystem::path> paths;
  /// When a file was last written or read, not counting the use lock.
  std::filesystem::file_time_type last_use;
};

/// The cache's files in `directory`, nullopt when it cannot be read as a whole.
/// A file that disappears meanwhile counts as that: somebody works there.
std::optional<CacheFiles> ListCacheFiles(
    const std::filesystem::path& directory) {
  CacheFiles files{.paths = {},
                   .last_use = std::filesystem::file_time_type::min()};
  std::error_code error;
  using Walk = std::filesystem::recursive_directory_iterator;
  for (Walk entry(directory, error), end; !error && entry != end;
       entry.increment(error)) {
    const auto type = entry->symlink_status(error).type();
    if (error)
      break;
    const auto relative = entry->path().lexically_relative(directory);
    if (type != std::filesystem::file_type::regular || relative == kInUseName)
      continue;
    const auto time = entry->last_write_time(error);
    if (error)
      break;
    files.last_use = std::max(files.last_use, time);
    if (IsCacheFile(relative))
      files.paths.push_back(entry->path());
  }
  if (error)
    return std::nullopt;
  std::ranges::stable_partition(
      files.paths, [](const std::filesystem::path& file) {
        return file.parent_path().filename() == "manifests" ||
               file.extension() == ".kvs";
      });
  return files;
}

/// When a server last started or stopped on `directory`: its start changes the
/// time of the directory, start and end that of the use lock.
std::filesystem::file_time_type LastServer(
    const std::filesystem::path& directory, std::error_code& error) {
  const auto time = std::filesystem::last_write_time(directory, error);
  if (error)
    return time;
  std::error_code missing;
  const auto lock =
      std::filesystem::last_write_time(directory / kInUseName, missing);
  return missing ? time : std::max(time, lock);
}

/// Below this directory every model has its automatic one.
std::string AutomaticRoot(const CacheDiskAutoInput& input) {
  return (input.xdg_cache_home.has_value()
              ? *input.xdg_cache_home
              : input.home.value_or("") + "/.cache") +
         "/superroc/kvcache";
}

}  // namespace

CacheDiskUse::CacheDiskUse(const std::string& directory) {
  // Another server may be emptying the directory just now. That takes seconds
  // at most; one that hangs there must not hang this start as well.
  constexpr int kTries = 200;
  constexpr auto kPause = std::chrono::milliseconds(50);
  for (int attempt = 0; attempt < kTries; ++attempt) {
    descriptor_ =
        LockFile(directory + "/" + kInUseName, O_CREAT, LOCK_SH | LOCK_NB);
    if (descriptor_ >= 0 || errno != EWOULDBLOCK)
      break;
    std::this_thread::sleep_for(kPause);
  }
  if (descriptor_ >= 0)
    (void)::futimens(descriptor_, nullptr);
}

CacheDiskUse::~CacheDiskUse() {
  if (descriptor_ < 0)
    return;
  // The conversations of a server that ran for weeks were in use until now.
  (void)::futimens(descriptor_, nullptr);
  ::close(descriptor_);
}

CacheDiskUse::CacheDiskUse(CacheDiskUse&& other) noexcept
    : descriptor_(std::exchange(other.descriptor_, -1)) {}

CacheDiskUse& CacheDiskUse::operator=(CacheDiskUse&& other) noexcept {
  std::swap(descriptor_, other.descriptor_);
  return *this;
}

std::uint64_t CacheDiskBytesBelow(const std::string& directory) {
  std::uint64_t bytes = 0;
  std::error_code error;
  using Walk = std::filesystem::recursive_directory_iterator;
  for (Walk entry(directory, error), end; !error && entry != end;
       entry.increment(error)) {
    std::error_code gone;  // a file can disappear between the two calls
    if (entry->symlink_status(gone).type() !=
            std::filesystem::file_type::regular ||
        gone)
      continue;
    const auto size = entry->file_size(gone);
    if (!gone)
      bytes += size;
  }
  return bytes;
}

CacheDiskPruned PruneIdleCacheDirectories(const std::string& keep,
                                          std::chrono::hours idle,
                                          std::filesystem::file_time_type now) {
  // Counted in hours: a huge `idle` would wrap in the clock's nanoseconds.
  const auto idle_since = [&](std::filesystem::file_time_type last_use) {
    return std::chrono::duration_cast<std::chrono::hours>(now - last_use) >=
           idle;
  };
  CacheDiskPruned pruned;
  const std::filesystem::path own(keep);
  std::error_code error;
  for (std::filesystem::directory_iterator entry(own.parent_path(), error), end;
       !error && entry != end; entry.increment(error)) {
    std::error_code failed;
    const std::filesystem::path& directory = entry->path();
    if (directory.filename() == own.filename() ||
        entry->symlink_status(failed).type() !=
            std::filesystem::file_type::directory ||
        failed)
      continue;
    const auto last_server = LastServer(directory, failed);
    if (failed || !idle_since(last_server))
      continue;
    std::optional<CacheFiles> files = ListCacheFiles(directory);
    if (!files || files->paths.empty() || !idle_since(files->last_use))
      continue;
    // A server that starts now waits for this lock and finds the directory
    // empty; one that runs holds it, or that of the Flash-Next cache.
    const HeldLock use(LockFile((directory / kInUseName).string(), O_CREAT,
                                LOCK_EX | LOCK_NB));
    if (use.descriptor < 0)
      continue;
    const std::filesystem::path owner = directory / "LOCK";
    const bool owned =
        std::filesystem::exists(std::filesystem::symlink_status(owner, failed));
    const HeldLock lock(owned ? LockFile(owner.string(), 0, LOCK_EX | LOCK_NB)
                              : -1);
    if (owned && lock.descriptor < 0)
      continue;
    // Once more under the locks: a server may have come and gone since.
    files = ListCacheFiles(directory);
    if (!files || files->paths.empty() || !idle_since(files->last_use))
      continue;
    std::uint64_t bytes = 0;
    for (const std::filesystem::path& file : files->paths) {
      failed.clear();
      const auto size = std::filesystem::file_size(file, failed);
      if (failed || !std::filesystem::remove(file, failed) || failed)
        break;
      bytes += size;
    }
    if (bytes != 0) {
      ++pruned.directories;
      pruned.bytes += bytes;
    }
  }
  return pruned;
}

FsProbe ProbeCacheDiskDirectory(const std::string& directory) {
  FsProbe probe{.writable = false,
                .read_only = false,
                .total_bytes = 0,
                .free_bytes = 0,
                .held_bytes = 0};
  struct statvfs fs{};
  if (statvfs(directory.c_str(), &fs) == 0) {
    probe.read_only = (fs.f_flag & ST_RDONLY) != 0;
    probe.total_bytes = static_cast<std::uint64_t>(fs.f_blocks) * fs.f_frsize;
    probe.free_bytes = static_cast<std::uint64_t>(fs.f_bavail) * fs.f_frsize;
  }
  const std::string probe_file =
      directory + "/.write-probe-" + std::to_string(::getpid());
  std::FILE* handle = std::fopen(probe_file.c_str(), "wb");
  if (handle != nullptr) {
    std::fclose(handle);
    std::remove(probe_file.c_str());
    probe.writable = true;
  }
  probe.held_bytes = CacheDiskBytesBelow(directory);
  return probe;
}

CacheDiskAutoResult ResolveCacheDisk(
    const CacheDiskAutoInput& input,
    const std::function<FsProbe(const std::string&)>& probe) {
  if (input.arg == "off") {
    return CacheDiskAutoResult{.enabled = false,
                               .automatic = false,
                               .directory = {},
                               .bytes = 0,
                               .reason = "off"};
  }
  if (!input.arg.empty() && input.arg != "auto") {
    // An explicit directory keeps the strict behaviour: no probing here, the
    // server fails at startup when the directory cannot be used.
    CacheDiskAutoResult result{.enabled = true,
                               .automatic = false,
                               .directory = input.arg,
                               .bytes = input.requested_bytes,
                               .reason = "ok"};
    // One of the automatic directories can be given by hand as well; the
    // servers that expire those have to see that it is in use.
    std::error_code error;
    const auto directory = std::filesystem::weakly_canonical(input.arg, error);
    if (!error &&
        std::filesystem::equivalent(directory.parent_path(),
                                    AutomaticRoot(input), error) &&
        !error) {
      std::filesystem::create_directory(directory, error);
      result.use = CacheDiskUse(directory.string());
    }
    return result;
  }
  // Automatic: a per-model directory under the user cache dir.
  CacheDiskAutoResult result{
      .enabled = true,
      .automatic = true,
      .directory = AutomaticRoot(input) + "/" + SanitizeModelId(input.model_id),
      .bytes =
          input.bytes_supplied ? input.requested_bytes : kCacheDiskLeastBytes,
      .reason = "ok"};
  std::error_code error;
  std::filesystem::create_directories(result.directory, error);
  if (!error) {
    std::filesystem::permissions(result.directory,
                                 std::filesystem::perms::owner_all, error);
  }
  if (error) {
    result.enabled = false;
    result.reason = "unwritable";
    return result;
  }
  // The store takes only a real directory of this user. An automatic one that
  // is a link, or another user's (a server started once as root), costs the
  // disk tier, not the model.
  struct stat status{};
  if (::lstat(result.directory.c_str(), &status) != 0 ||
      !S_ISDIR(status.st_mode) || status.st_uid != ::geteuid()) {
    result.enabled = false;
    result.reason = "not_private";
    return result;
  }
  // Taken before other directories are emptied: two servers that start at the
  // same time would otherwise empty each other's.
  result.use = CacheDiskUse(result.directory);
  if (input.expire_days != 0)
    result.pruned = PruneIdleCacheDirectories(
        result.directory, std::chrono::hours(24) * input.expire_days);
  const FsProbe fs = probe(result.directory);
  if (!fs.writable) {
    result.enabled = false;
    result.reason = "unwritable";
    return result;
  }
  if (fs.read_only) {
    result.enabled = false;
    result.reason = "read_only";
    return result;
  }
  const std::uint64_t floor = std::max(
      kAutoFloorBytes, std::min(fs.total_bytes / 10, kAutoFloorCapBytes));
  // What the directory holds already counts as room: a restart would
  // otherwise shrink a well-filled cache, or turn it off.
  const std::uint64_t available = fs.free_bytes + fs.held_bytes;
  const std::uint64_t room = available > floor ? available - floor : 0;
  if (room < result.bytes) {
    result.bytes = room;
  }
  if (result.bytes < kAutoMinimumBytes) {
    result.enabled = false;
    result.reason = "low_space";
    result.free_bytes = fs.free_bytes;
    result.floor_bytes = floor;
    const std::uint64_t all = CacheDiskBytesBelow(
        std::filesystem::path(result.directory).parent_path().string());
    result.others_bytes = all > fs.held_bytes ? all - fs.held_bytes : 0;
    return result;
  }
  // Every served model has its own directory, so one may not take most of the
  // disk: a quarter of what is free, but the least budget where that fits.
  if (!input.bytes_supplied)
    result.room_bytes =
        std::min(room, std::max(kCacheDiskLeastBytes, available / 4));
  return result;
}

}  // namespace superroc::server
