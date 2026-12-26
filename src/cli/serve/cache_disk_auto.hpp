#ifndef SUPERROC_SERVER_CACHE_DISK_AUTO_HPP_
#define SUPERROC_SERVER_CACHE_DISK_AUTO_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace superroc::server {

/// The automatic budget holds this many saved conversations of this many
/// tokens each, between the least and the most.
inline constexpr std::uint64_t kCacheDiskConversations = 16;
inline constexpr std::size_t kCacheDiskConversationTokens = 24 * 1024;
inline constexpr std::uint64_t kCacheDiskLeastBytes = std::uint64_t{8} << 30;
inline constexpr std::uint64_t kCacheDiskMostBytes = std::uint64_t{32} << 30;

/// A byte budget and the one word that says what decided it.
struct CacheDiskSize {
  std::uint64_t bytes;
  std::string_view reason;
};

/// The automatic disk budget of a loaded model. `conversation_bytes` is what
/// one conversation of kCacheDiskConversationTokens takes, nullopt when the
/// model cannot say; `room_bytes` is CacheDiskAutoResult::room_bytes.
[[nodiscard]] constexpr CacheDiskSize SizeCacheDisk(
    std::optional<std::uint64_t> conversation_bytes, std::uint64_t room_bytes) {
  CacheDiskSize size{.bytes = kCacheDiskLeastBytes, .reason = "size_unknown"};
  if (conversation_bytes.has_value()) {
    // Compared before multiplying, so a huge claim cannot wrap.
    if (*conversation_bytes > kCacheDiskMostBytes / kCacheDiskConversations) {
      size = {.bytes = kCacheDiskMostBytes, .reason = "most"};
    } else {
      size = {.bytes = *conversation_bytes * kCacheDiskConversations,
              .reason = "conversations"};
      if (size.bytes < kCacheDiskLeastBytes)
        size = {.bytes = kCacheDiskLeastBytes, .reason = "least"};
    }
  }
  if (size.bytes > room_bytes)
    size = {.bytes = room_bytes, .reason = "free_space"};
  return size;
}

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
  /// Bytes of the files already in the directory. They are the cache's own,
  /// so a restart may keep them on top of the free space.
  std::uint64_t held_bytes{0};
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
  /// Set when nobody chose a byte budget: SizeCacheDisk picks it from the
  /// loaded model, up to this many bytes (a quarter of the free space, or the
  /// least budget where that is more and fits). `bytes` is the budget until
  /// then.
  std::optional<std::uint64_t> room_bytes{};
};

/// statvfs for the space and the read-only flag, create + unlink of
/// ".write-probe-<pid>" for writability, and a walk of the directory for the
/// bytes it holds.
[[nodiscard]] FsProbe ProbeCacheDiskDirectory(const std::string& directory);

/// Resolves --cache-disk. "off" disables the tier; "" or "auto" picks a
/// per-model directory under the user cache dir (created 0700), limits the
/// byte budget to the free space, and disables the tier with a
/// reason when the directory is unusable or too small; anything else is an
/// explicit directory and keeps the strict behaviour (the server fails at
/// startup when it cannot be used).
[[nodiscard]] CacheDiskAutoResult ResolveCacheDisk(
    const CacheDiskAutoInput& input,
    const std::function<FsProbe(const std::string&)>& probe);

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_CACHE_DISK_AUTO_HPP_
