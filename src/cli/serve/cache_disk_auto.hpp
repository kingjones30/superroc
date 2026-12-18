#ifndef SUPERROC_SERVER_CACHE_DISK_AUTO_HPP_
#define SUPERROC_SERVER_CACHE_DISK_AUTO_HPP_

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

namespace superroc::server {

/// The raw --cache-disk option plus everything its resolution may read. The
/// environment values are passed in (not read here) so tests can inject them.
struct CacheDiskAutoInput {
  /// The option as given: "", "auto", "off", or an explicit directory.
  std::string arg;
  /// --served-model-name if given, else the model file stem; names the
  /// automatic per-model directory.
  std::string model_id;
  std::optional<std::string> xdg_cache_home;
  std::optional<std::string> home;
  /// --cache-disk-bytes as parsed.
  std::uint64_t requested_bytes;
  /// Whether --cache-disk-bytes was on the command line.
  bool bytes_supplied;
};

/// What the filesystem says about the resolved directory.
struct FsProbe {
  bool writable;
  bool read_only;
  std::uint64_t total_bytes;
  std::uint64_t free_bytes;
};

/// One --cache-disk resolution: `enabled` says whether the server uses a disk
/// tier at all, `automatic` says the directory was chosen here (so a later
/// refusal falls back to RAM with a warning instead of failing), and `reason`
/// is the one-word outcome the startup log prints.
struct CacheDiskAutoResult {
  bool enabled;
  bool automatic;
  std::string directory;
  std::uint64_t bytes;
  std::string reason;
};

/// statvfs for the space and the read-only flag, create + unlink of
/// ".write-probe-<pid>" for writability.
[[nodiscard]] FsProbe ProbeCacheDiskDirectory(const std::string& directory);

/// Resolves --cache-disk. "off" disables the tier; "" or "auto" picks a
/// per-model directory under the user cache dir (created 0700), right-sizes
/// the byte budget against the free space, and disables the tier with a
/// reason when the directory is unusable or too small; anything else is an
/// explicit directory and keeps the strict behaviour (the server fails at
/// startup when it cannot be used).
[[nodiscard]] CacheDiskAutoResult ResolveCacheDisk(
    const CacheDiskAutoInput& input,
    const std::function<FsProbe(const std::string&)>& probe);

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_CACHE_DISK_AUTO_HPP_
