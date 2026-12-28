// Unit tests for the --cache-disk "auto" resolution: directory choice, byte
// budget, and the fallbacks that keep the server loadable. CPU only, with a
// fake filesystem probe; the automatic directory is created under a unique
// temp root and removed at the end of each case.

#include "src/cli/serve/cache_disk_auto.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

namespace server = ::superroc::server;

int failures = 0;

void Expect(bool condition, const std::string& message) {
  std::cout << (condition ? "PASS " : "FAIL ") << message << "\n";
  if (!condition) {
    ++failures;
  }
}

const std::function<server::FsProbe(const std::string&)>& HealthyProbe() {
  static const std::function<server::FsProbe(const std::string&)> probe =
      [](const std::string&) {
        return server::FsProbe{.writable = true,
                               .read_only = false,
                               .total_bytes = std::uint64_t{1024} << 30,
                               .free_bytes = std::uint64_t{512} << 30};
      };
  return probe;
}

server::CacheDiskAutoInput Input(std::string arg, std::string model_id,
                                 std::optional<std::string> xdg,
                                 std::optional<std::string> home,
                                 std::uint64_t bytes, bool supplied) {
  return server::CacheDiskAutoInput{.arg = std::move(arg),
                                    .model_id = std::move(model_id),
                                    .xdg_cache_home = std::move(xdg),
                                    .home = std::move(home),
                                    .requested_bytes = bytes,
                                    .bytes_supplied = supplied};
}

std::string UniqueTempDir(const std::string& name) {
  std::error_code error;
  const std::filesystem::path base =
      std::filesystem::temp_directory_path(error);
  if (error) {
    std::cerr << "temp_directory_path failed: " << error.message() << "\n";
    std::exit(1);
  }
  for (int attempt = 0;; ++attempt) {
    const std::filesystem::path path =
        base / (name + "-" + std::to_string(::getpid()) + "-" +
                std::to_string(attempt));
    error.clear();
    if (std::filesystem::create_directories(path, error) && !error) {
      return path.string();
    }
    if (error && error != std::errc::file_exists) {
      std::cerr << "create_directories failed: " << error.message() << "\n";
      std::exit(1);
    }
    error.clear();
  }
}

void RemoveTempTree(const std::string& path) {
  std::error_code error;
  std::filesystem::remove_all(path, error);
}

using Clock = std::filesystem::file_time_type::clock;
constexpr const char* kPiece = "0123456789abcdef0123456789abcdef.bin";

void Write(const std::filesystem::path& path, std::size_t bytes) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream(path) << std::string(bytes, 'x');
}

/// Dates everything below `directory`, and itself, `age` back.
void Age(const std::filesystem::path& directory, std::chrono::hours age) {
  for (const auto& entry :
       std::filesystem::recursive_directory_iterator(directory))
    if (!entry.is_symlink())
      std::filesystem::last_write_time(entry.path(), Clock::now() - age);
  std::filesystem::last_write_time(directory, Clock::now() - age);
}

/// The automatic directory `name` of a model that nobody served for `age`:
/// two whole conversations of 1,000 bytes together, one with its rows in a
/// pack of 100, pieces of 234.
std::filesystem::path OldCache(const std::filesystem::path& root,
                               const std::string& name,
                               std::chrono::hours age) {
  const std::filesystem::path directory = root / name;
  Write(directory / "one.kvc", 900);
  Write(directory / ".tmp-two", 100);
  Write(directory / "two.kvs", 40);
  Write(directory / "0123456789abcdef0123456789abcdef.kvp", 60);
  Write(directory / "v2" / "manifests" / kPiece, 4);
  Write(directory / "v2" / "chunks" / kPiece, 200);
  Write(directory / "v2" / "private" / kPiece, 20);
  Write(directory / "v2" / "tmp" / kPiece, 10);
  Age(directory, age);
  return directory;
}
constexpr std::uint64_t kOldCacheBytes = 1334;

/// Whether another server could empty `directory` now.
bool CouldBeEmptied(const std::filesystem::path& directory) {
  const int descriptor =
      ::open((directory / ".in-use").c_str(), O_RDWR | O_CLOEXEC);
  if (descriptor < 0)
    return true;
  const bool locked = ::flock(descriptor, LOCK_EX | LOCK_NB) == 0;
  ::close(descriptor);
  return locked;
}

}  // namespace

int main() {
  // (a) XDG_CACHE_HOME set: the per-model directory lives under it.
  {
    const std::string xdg = UniqueTempDir("cache-disk-auto-xdg");
    const server::CacheDiskAutoResult result = server::ResolveCacheDisk(
        Input("auto", "proof", xdg, std::nullopt, 0, false), HealthyProbe());
    Expect(
        result.directory == xdg + "/superroc/kvcache/proof",
        "XDG set -> $XDG/superroc/kvcache/<id> (got " + result.directory + ")");
    Expect(result.enabled && result.automatic, "auto resolves enabled");
    Expect(result.bytes == (std::uint64_t{8} << 30), "default budget is 8 GiB");
    Expect(result.reason == "ok", "healthy probe reason ok");
    std::error_code error;
    const auto permissions =
        std::filesystem::status(result.directory, error).permissions();
    Expect(!error && permissions == std::filesystem::perms::owner_all,
           "automatic directory is 0700");
    RemoveTempTree(xdg);
  }

  // (b) XDG_CACHE_HOME unset: the per-model directory lives under $HOME/.cache.
  {
    const std::string home = UniqueTempDir("cache-disk-auto-home");
    const server::CacheDiskAutoResult result = server::ResolveCacheDisk(
        Input("auto", "proof", std::nullopt, home, 0, false), HealthyProbe());
    Expect(result.directory == home + "/.cache/superroc/kvcache/proof",
           "XDG unset -> $HOME/.cache/superroc/kvcache/<id> (got " +
               result.directory + ")");
    RemoveTempTree(home);
  }

  // (b2) An automatic directory that is a link, or belongs to somebody else,
  // turns the tier off: the store would refuse it and the model with it.
  {
    const std::string xdg = UniqueTempDir("cache-disk-auto-link");
    const std::filesystem::path root =
        std::filesystem::path(xdg) / "superroc" / "kvcache";
    std::filesystem::create_directories(root);
    std::filesystem::create_directory(std::filesystem::path(xdg) / "elsewhere");
    std::filesystem::create_directory_symlink(
        std::filesystem::path(xdg) / "elsewhere", root / "linked");
    const server::CacheDiskAutoResult linked = server::ResolveCacheDisk(
        Input("auto", "linked", xdg, std::nullopt, 0, false), HealthyProbe());
    Expect(
        !linked.enabled && linked.automatic && linked.reason == "not_private",
        "a link -> RAM only (got " + linked.reason + ")");
    if (::geteuid() == 0) {
      std::filesystem::create_directory(root / "foreign");
      Expect(::chown((root / "foreign").c_str(), 12345, 12345) == 0,
             "the test can give the directory away");
      const server::CacheDiskAutoResult foreign = server::ResolveCacheDisk(
          Input("auto", "foreign", xdg, std::nullopt, 0, false),
          HealthyProbe());
      Expect(
          !foreign.enabled && foreign.reason == "not_private",
          "another user's directory -> RAM only (got " + foreign.reason + ")");
    }
    RemoveTempTree(xdg);
  }

  // (c) "off" disables the tier.
  {
    const server::CacheDiskAutoResult result = server::ResolveCacheDisk(
        Input("off", "proof", std::nullopt, std::nullopt, 0, false),
        HealthyProbe());
    Expect(!result.enabled && !result.automatic && result.reason == "off",
           "off -> disabled, reason off");
  }

  // (d) An explicit directory passes through, not automatic.
  {
    const server::CacheDiskAutoResult result = server::ResolveCacheDisk(
        Input("/data/kv", "proof", std::nullopt, std::nullopt,
              std::uint64_t{4} << 30, true),
        HealthyProbe());
    Expect(
        result.enabled && !result.automatic && result.directory == "/data/kv" &&
            result.bytes == (std::uint64_t{4} << 30) && result.reason == "ok",
        "explicit DIR passes through unchanged");
  }

  // (e) Characters outside [A-Za-z0-9._-] become '_'.
  {
    const std::string xdg = UniqueTempDir("cache-disk-auto-sanitize");
    const server::CacheDiskAutoResult result = server::ResolveCacheDisk(
        Input("auto", "a/b c", xdg, std::nullopt, 0, false), HealthyProbe());
    Expect(result.directory == xdg + "/superroc/kvcache/a_b_c",
           "model id 'a/b c' -> a_b_c (got " + result.directory + ")");
    RemoveTempTree(xdg);
  }

  // (f) Without --cache-disk-bytes the budget is 8 GiB until the model is
  // loaded, and the room for the final one is reported; a supplied value is
  // kept and leaves nothing to size.
  {
    const std::string xdg = UniqueTempDir("cache-disk-auto-bytes");
    const server::CacheDiskAutoResult default_bytes = server::ResolveCacheDisk(
        Input("auto", "proof", xdg, std::nullopt, 0, false), HealthyProbe());
    Expect(default_bytes.bytes == (std::uint64_t{8} << 30) &&
               default_bytes.room_bytes == (std::uint64_t{128} << 30),
           "no --cache-disk-bytes -> 8 GiB, sized later up to a quarter");
    const server::CacheDiskAutoResult supplied = server::ResolveCacheDisk(
        Input("auto", "proof", xdg, std::nullopt, std::uint64_t{3} << 30, true),
        HealthyProbe());
    Expect(supplied.bytes == (std::uint64_t{3} << 30) &&
               !supplied.room_bytes.has_value(),
           "supplied --cache-disk-bytes kept, never sized from the model");
    RemoveTempTree(xdg);
  }

  // (g) An unwritable directory disables the tier.
  {
    const server::CacheDiskAutoResult result = server::ResolveCacheDisk(
        Input("auto", "proof", UniqueTempDir("cache-disk-auto-unwritable"),
              std::nullopt, 0, false),
        [](const std::string&) {
          return server::FsProbe{.writable = false,
                                 .read_only = false,
                                 .total_bytes = std::uint64_t{1024} << 30,
                                 .free_bytes = std::uint64_t{512} << 30};
        });
    Expect(!result.enabled && result.reason == "unwritable",
           "unwritable -> disabled");
  }

  // (h) A read-only filesystem disables the tier.
  {
    const server::CacheDiskAutoResult result = server::ResolveCacheDisk(
        Input("auto", "proof", UniqueTempDir("cache-disk-auto-readonly"),
              std::nullopt, 0, false),
        [](const std::string&) {
          return server::FsProbe{.writable = true,
                                 .read_only = true,
                                 .total_bytes = std::uint64_t{1024} << 30,
                                 .free_bytes = std::uint64_t{512} << 30};
        });
    Expect(!result.enabled && result.reason == "read_only",
           "read_only -> disabled");
  }

  // (h2) A large disk that is mostly full of models: 1800 GiB, 131 GiB free.
  // The floor stops at 32 GiB, so the default 8 GiB budget fits.
  {
    const server::CacheDiskAutoResult result = server::ResolveCacheDisk(
        Input("auto", "proof", UniqueTempDir("cache-disk-auto-bigdisk"),
              std::nullopt, 0, false),
        [](const std::string&) {
          return server::FsProbe{.writable = true,
                                 .read_only = false,
                                 .total_bytes = std::uint64_t{1800} << 30,
                                 .free_bytes = std::uint64_t{131} << 30};
        });
    Expect(result.enabled && result.bytes == (std::uint64_t{8} << 30),
           "1800 GiB disk with 131 GiB free -> enabled at 8 GiB");
  }

  // (i) free = floor + 2 GiB: the budget is right-sized to 2 GiB, enabled.
  {
    const server::CacheDiskAutoResult result = server::ResolveCacheDisk(
        Input("auto", "proof", UniqueTempDir("cache-disk-auto-floor"),
              std::nullopt, 0, false),
        [](const std::string&) {
          return server::FsProbe{.writable = true,
                                 .read_only = false,
                                 .total_bytes = std::uint64_t{100} << 30,
                                 .free_bytes = (std::uint64_t{10} << 30) +
                                               (std::uint64_t{2} << 30)};
        });
    Expect(result.enabled && result.bytes == (std::uint64_t{2} << 30) &&
               result.reason == "ok",
           "floor + 2 GiB free -> 2 GiB enabled");
  }

  // (j) free = floor + 0.5 GiB: under the 1 GiB minimum, RAM only.
  {
    const server::CacheDiskAutoResult result = server::ResolveCacheDisk(
        Input("auto", "proof", UniqueTempDir("cache-disk-auto-low"),
              std::nullopt, 0, false),
        [](const std::string&) {
          return server::FsProbe{.writable = true,
                                 .read_only = false,
                                 .total_bytes = std::uint64_t{100} << 30,
                                 .free_bytes = (std::uint64_t{10} << 30) +
                                               (std::uint64_t{512} << 20)};
        });
    Expect(!result.enabled && result.reason == "low_space",
           "floor + 0.5 GiB free -> low_space");
  }

  // (k) A restart with a well-filled cache: 24 GiB held, 32 GiB free on a
  // disk whose floor is 32 GiB. The held bytes are room, so the cache stays
  // on and keeps them; counting free space alone would turn it off.
  {
    const std::string xdg = UniqueTempDir("cache-disk-auto-restart");
    const server::CacheDiskAutoResult result = server::ResolveCacheDisk(
        Input("auto", "proof", xdg, std::nullopt, 0, false),
        [](const std::string&) {
          return server::FsProbe{.writable = true,
                                 .read_only = false,
                                 .total_bytes = std::uint64_t{1800} << 30,
                                 .free_bytes = std::uint64_t{32} << 30,
                                 .held_bytes = std::uint64_t{24} << 30};
        });
    Expect(result.enabled && result.room_bytes == (std::uint64_t{14} << 30),
           "bytes the cache already holds count as room");
    RemoveTempTree(xdg);
  }

  // (l) The real probe counts the files below the directory.
  {
    const std::string dir = UniqueTempDir("cache-disk-auto-held");
    std::filesystem::create_directories(dir + "/v2/chunks");
    std::ofstream(dir + "/one.kvc") << std::string(1000, 'x');
    std::ofstream(dir + "/v2/chunks/two.bin") << std::string(234, 'x');
    const server::FsProbe probe = server::ProbeCacheDiskDirectory(dir);
    Expect(probe.writable && probe.held_bytes == 1234,
           "probe counts held bytes (got " + std::to_string(probe.held_bytes) +
               ")");
    RemoveTempTree(dir);
  }

  // (m) The size follows the model: 16 conversations, 8 to 32 GiB, at most a
  // quarter of the free space (what the cache holds counts as free), and never
  // into the floor. The disk has 1,800 GiB, its floor is 32 GiB.
  {
    constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;
    constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
    struct Row {
      const char* what;
      std::uint64_t free_gib, held_gib;
      std::optional<std::uint64_t> conversation;
      std::uint64_t mib;  // the size, 0: the tier is off
      std::string_view reason;
    };
    for (const Row& row : {
             Row{"plenty, small model", 900, 0, 200 * kMiB, 8192, "least"},
             Row{"plenty, middle model", 900, 0, 1536 * kMiB, 24576,
                 "conversations"},
             Row{"plenty, large model", 900, 0, 3700 * kMiB, 32768, "most"},
             Row{"plenty, a claim that would wrap", 900, 0, ~std::uint64_t{0},
                 32768, "most"},
             Row{"plenty, unknown size", 900, 0, std::nullopt, 8192,
                 "size_unknown"},
             Row{"46 GiB free", 46, 0, 3700 * kMiB, 11776, "free_space"},
             Row{"46 GiB free, small model", 46, 0, 200 * kMiB, 8192, "least"},
             Row{"46 GiB free, unknown size", 46, 0, std::nullopt, 8192,
                 "size_unknown"},
             Row{"46 GiB free, 8 held", 46, 8, 3700 * kMiB, 13824,
                 "free_space"},
             // A restart after "46 GiB free" filled up: the same budget.
             Row{"34 GiB free, 12 held", 34, 12, 3700 * kMiB, 11776,
                 "free_space"},
             Row{"nearly full disk", 35, 0, 3700 * kMiB, 3072, "free_space"},
             Row{"nearly full disk, unknown size", 35, 0, std::nullopt, 3072,
                 "free_space"},
             Row{"full disk", 32, 0, 3700 * kMiB, 0, "low_space"},
         }) {
      const std::string xdg = UniqueTempDir("cache-disk-auto-size");
      const server::CacheDiskAutoResult result = server::ResolveCacheDisk(
          Input("auto", "proof", xdg, std::nullopt, 0, false),
          [&](const std::string&) {
            return server::FsProbe{.writable = true,
                                   .read_only = false,
                                   .total_bytes = 1800 * kGiB,
                                   .free_bytes = row.free_gib * kGiB,
                                   .held_bytes = row.held_gib * kGiB};
          });
      server::CacheDiskSize size{.bytes = 0, .reason = result.reason};
      if (result.enabled && result.room_bytes.has_value())
        size = server::SizeCacheDisk(row.conversation, *result.room_bytes);
      Expect(size.bytes == row.mib * kMiB && size.reason == row.reason,
             std::string(row.what) + " (got " +
                 std::to_string(size.bytes / kMiB) + " MiB " +
                 std::string(size.reason) + ")");
      RemoveTempTree(xdg);
    }
  }

  // (n) --cache-disk-expire-days: what goes and what stays.
  {
    using std::chrono::hours;
    constexpr hours kDay{24};
    const std::filesystem::path root = UniqueTempDir("cache-disk-auto-expire");
    const auto own = OldCache(root, "own", 9 * kDay);
    const auto idle = OldCache(root, "idle", 4 * kDay);
    const auto young = OldCache(root, "young", 2 * kDay);
    const auto read = OldCache(root, "read", 9 * kDay);
    std::filesystem::last_write_time(read / "one.kvc", Clock::now() - 2 * kDay);
    const auto started = OldCache(root, "started", 9 * kDay);
    std::filesystem::last_write_time(started, Clock::now() - 2 * kDay);
    const auto stopped = OldCache(root, "stopped", 9 * kDay);
    Write(stopped / ".in-use", 0);
    std::filesystem::last_write_time(stopped / ".in-use",
                                     Clock::now() - 2 * kDay);
    std::filesystem::last_write_time(stopped, Clock::now() - 9 * kDay);
    const auto used = OldCache(root, "used", 9 * kDay);
    const server::CacheDiskUse use(used.string());
    Age(used, 9 * kDay);
    const auto flash = OldCache(root, "flash", 9 * kDay);
    Write(flash / "LOCK", 0);
    Age(flash, 9 * kDay);
    const int owner = ::open((flash / "LOCK").c_str(), O_RDWR | O_CLOEXEC);
    Expect(use.held() && ::flock(owner, LOCK_EX | LOCK_NB) == 0,
           "the two locks are held");

    // Not the cache's: names it never writes, a link to a file, a directory
    // behind a link, files next to the directories, a directory without cache.
    const auto mixed = OldCache(root, "mixed", 9 * kDay);
    const std::vector<std::filesystem::path> foreign = {
        mixed / "notes.txt",
        mixed / "v2" / "chunks" / "short.bin",
        mixed / "v2" / "other" / kPiece,
        mixed / "deep" / "one.kvc",
        mixed / "vx" / "chunks" / kPiece,
        root / "beside.kvc",
        root / "plain" / "readme",
    };
    for (const auto& path : foreign)
      Write(path, 7);
    const std::filesystem::path outside =
        UniqueTempDir("cache-disk-auto-outside");
    const auto target = OldCache(outside, "target", 9 * kDay);
    std::filesystem::create_symlink(target / "one.kvc", mixed / "link.kvc");
    std::filesystem::create_directory_symlink(target, root / "linked");
    std::filesystem::create_directory_symlink(target / "v2", mixed / "v3");
    Age(mixed, 9 * kDay);

    const server::CacheDiskPruned pruned =
        server::PruneIdleCacheDirectories(own.string(), 3 * kDay);
    Expect(pruned.directories == 2 && pruned.bytes == 2 * kOldCacheBytes,
           "two idle directories are emptied (got " +
               std::to_string(pruned.directories) + ", " +
               std::to_string(pruned.bytes) + " bytes)");
    const auto bytes = [](const std::filesystem::path& directory) {
      return server::CacheDiskBytesBelow(directory.string());
    };
    Expect(std::filesystem::is_directory(idle) && bytes(idle) == 0,
           "an idle directory stays, empty");
    for (const auto& kept : {own, young, read, started, stopped, used, flash})
      Expect(bytes(kept) == kOldCacheBytes,
             kept.filename().string() + " keeps its conversations");
    for (const auto& path : foreign)
      Expect(
          std::filesystem::exists(path),
          "not the cache's, stays: " + path.lexically_relative(root).string());
    Expect(std::filesystem::is_symlink(mixed / "link.kvc") &&
               std::filesystem::is_symlink(root / "linked") &&
               bytes(target) == kOldCacheBytes,
           "links stay, and so does what they lead to");
    Expect(
        server::PruneIdleCacheDirectories(own.string(), 3 * kDay).directories ==
            0,
        "a second run finds nothing");
    // 4,294,967,295 days are more nanoseconds than the clock can count.
    Expect(server::PruneIdleCacheDirectories(own.string(),
                                             kDay * std::int64_t{4294967295})
                   .directories == 0,
           "the largest number of days removes nothing");
    ::close(owner);
    RemoveTempTree(outside.string());
    RemoveTempTree(root.string());
  }

  // (o) The lock of a running server: held for the life of the object that
  // owns it, wherever it was moved to, and dated when it ends.
  {
    const std::filesystem::path directory =
        UniqueTempDir("cache-disk-auto-use");
    {
      server::CacheDiskUse outer;
      {
        server::CacheDiskUse inner(directory.string());
        const server::CacheDiskUse second(directory.string());
        Expect(inner.held() && second.held(), "two servers share a directory");
        outer = std::move(inner);
      }
      Expect(outer.held() && !CouldBeEmptied(directory),
             "a moved lock outlives the scope it was taken in");
      Age(directory, std::chrono::hours(240));
    }
    Expect(CouldBeEmptied(directory), "the lock ends with its owner");
    Expect(
        Clock::now() - std::filesystem::last_write_time(directory / ".in-use") <
            std::chrono::hours(1),
        "the end of a server counts as use");
    Expect(!server::CacheDiskUse((directory / "missing").string()).held(),
           "a directory that is not there cannot be held");
    RemoveTempTree(directory.string());
  }

  // (p) The whole resolution: nothing goes without the option; with it the
  // freed bytes are room, and the own directory is held before others are
  // emptied, so that two servers cannot empty each other's.
  {
    const std::string xdg = UniqueTempDir("cache-disk-auto-days");
    const std::filesystem::path root =
        std::filesystem::path(xdg) / "superroc" / "kvcache";
    const auto own = OldCache(root, "own", std::chrono::hours(240));
    const auto old = OldCache(root, "old", std::chrono::hours(240));
    // A disk of 100 GiB where the other model's 1,234 bytes stand for 6 GiB.
    const auto probe = [&](const std::string&) {
      const bool full =
          server::CacheDiskBytesBelow(old.string()) == kOldCacheBytes;
      return server::FsProbe{
          .writable = true,
          .read_only = false,
          .total_bytes = std::uint64_t{100} << 30,
          .free_bytes = std::uint64_t{full ? 10U : 16U} << 30,
          .held_bytes = kOldCacheBytes};
    };
    server::CacheDiskAutoInput input =
        Input("auto", "own", xdg, std::nullopt, 0, false);
    const server::CacheDiskAutoResult kept =
        server::ResolveCacheDisk(input, probe);
    Expect(!kept.enabled && kept.reason == "low_space" &&
               kept.pruned.directories == 0 &&
               server::CacheDiskBytesBelow(old.string()) == kOldCacheBytes,
           "without the option nothing is removed");
    Expect(kept.free_bytes == (std::uint64_t{10} << 30) &&
               kept.floor_bytes == (std::uint64_t{10} << 30) &&
               kept.others_bytes == kOldCacheBytes,
           "low_space says what is free, kept free and held by others");
    input.expire_days = 3;
    const server::CacheDiskAutoResult result =
        server::ResolveCacheDisk(input, probe);
    Expect(result.enabled && result.pruned.directories == 1 &&
               result.pruned.bytes == kOldCacheBytes &&
               result.bytes == (std::uint64_t{6} << 30) + kOldCacheBytes,
           "the freed bytes count for the budget (got " +
               std::to_string(result.bytes) + ")");
    Expect(result.use.held() && !CouldBeEmptied(own) &&
               server::CacheDiskBytesBelow(own.string()) == kOldCacheBytes,
           "the own directory is held and keeps its conversations");
    // Two servers that start at the same time, both after a long pause.
    const auto one = OldCache(root, "one", std::chrono::hours(240));
    const auto two = OldCache(root, "two", std::chrono::hours(240));
    input.model_id = "one";
    server::CacheDiskPruned other;
    const server::CacheDiskAutoResult first =
        server::ResolveCacheDisk(input, [&](const std::string& directory) {
          return server::ProbeCacheDiskDirectory(directory);
        });
    Age(one, std::chrono::hours(240));
    other =
        server::PruneIdleCacheDirectories(two.string(), std::chrono::hours(72));
    Expect(first.use.held() && other.directories == 0 &&
               server::CacheDiskBytesBelow(one.string()) == kOldCacheBytes,
           "a server that starts holds its directory at once");
    RemoveTempTree(xdg);
  }

  // (q) An automatic directory given by hand is held as well, one elsewhere
  // gets no file.
  {
    const std::string xdg = UniqueTempDir("cache-disk-auto-hand");
    const std::filesystem::path root =
        std::filesystem::path(xdg) / "superroc" / "kvcache";
    std::filesystem::create_directories(root);
    const server::CacheDiskAutoResult inside = server::ResolveCacheDisk(
        Input((root / "model").string(), "proof", xdg, std::nullopt, 1, true),
        HealthyProbe());
    Expect(inside.use.held() && !inside.automatic &&
               !CouldBeEmptied(root / "model"),
           "an automatic directory given by hand is held");
    const std::filesystem::path elsewhere =
        std::filesystem::path(xdg) / "elsewhere";
    std::filesystem::create_directories(elsewhere);
    const server::CacheDiskAutoResult outside = server::ResolveCacheDisk(
        Input(elsewhere.string(), "proof", xdg, std::nullopt, 1, true),
        HealthyProbe());
    Expect(!outside.use.held() && std::filesystem::is_empty(elsewhere),
           "a directory elsewhere is left alone");
    RemoveTempTree(xdg);
  }

  if (failures != 0) {
    std::cout << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "cache disk auto tests passed\n";
  return 0;
}
