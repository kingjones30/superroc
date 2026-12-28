#ifndef SUPERROC_SERVER_CACHE_DISK_AUTO_HPP_
#define SUPERROC_SERVER_CACHE_DISK_AUTO_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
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

/// Idle days after which a server removes what other models left behind.
inline constexpr std::uint32_t kCacheDiskExpireDays = 30;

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
  /// --cache-disk-expire-days (a server's default: kCacheDiskExpireDays): 0
  /// keeps what other models left behind.
  std::uint32_t expire_days{0};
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

/// What PruneIdleCacheDirectories removed.
struct CacheDiskPruned {
  std::uint32_t directories{0};
  std::uint64_t bytes{0};
};

/// Keeps an automatic directory from being emptied by another server for as
/// long as the object lives: a shared lock on its file ".in-use", whose time
/// says when the last server started or stopped there. Failing to take it is
/// not an error; the directory then only has its age.
class CacheDiskUse {
public:
  CacheDiskUse() = default;
  explicit CacheDiskUse(const std::string& directory);
  ~CacheDiskUse();
  CacheDiskUse(CacheDiskUse&& other) noexcept;
  CacheDiskUse& operator=(CacheDiskUse&& other) noexcept;
  CacheDiskUse(const CacheDiskUse&) = delete;
  CacheDiskUse& operator=(const CacheDiskUse&) = delete;

  [[nodiscard]] bool held() const noexcept { return descriptor_ >= 0; }

private:
  int descriptor_{-1};
};

/// Empties the automatic directories next to `keep` that nobody used for
/// `idle`: no server started or stopped there, and no file was written or read.
/// A route whose name holds a version gets a new directory with every version,
/// and nothing else ever removes the old ones. Only the cache's own files go,
/// by their names; the directories and all other files stay, and so does
/// everything in a directory that a server holds (CacheDiskUse, or the lock of
/// a Flash-Next cache). Links are not followed.
CacheDiskPruned PruneIdleCacheDirectories(
    const std::string& keep, std::chrono::hours idle,
    std::filesystem::file_time_type now =
        std::filesystem::file_time_type::clock::now());

/// Bytes of the regular files below `directory`; links are not followed.
[[nodiscard]] std::uint64_t CacheDiskBytesBelow(const std::string& directory);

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
  /// Held for as long as this lives; a server moves it to where its life ends.
  CacheDiskUse use{};
  /// What --cache-disk-expire-days removed before the space was measured.
  CacheDiskPruned pruned{};
  /// For the log where `reason` is "low_space": what is free, what an
  /// automatic cache leaves free, and what other models' directories hold.
  std::uint64_t free_bytes{0};
  std::uint64_t floor_bytes{0};
  std::uint64_t others_bytes{0};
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
