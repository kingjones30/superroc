// Unit tests for the --cache-disk "auto" resolution: directory choice, byte
// budget, and the fallbacks that keep the server loadable. CPU only, with a
// fake filesystem probe; the automatic directory is created under a unique
// temp root and removed at the end of each case.

#include "src/cli/serve/cache_disk_auto.hpp"

#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <optional>
#include <string>
#include <system_error>
#include <utility>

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

  // (f) The 8 GiB default, and a supplied --cache-disk-bytes is kept.
  {
    const std::string xdg = UniqueTempDir("cache-disk-auto-bytes");
    const server::CacheDiskAutoResult default_bytes = server::ResolveCacheDisk(
        Input("auto", "proof", xdg, std::nullopt, 0, false), HealthyProbe());
    Expect(default_bytes.bytes == (std::uint64_t{8} << 30),
           "no --cache-disk-bytes -> 8 GiB");
    const server::CacheDiskAutoResult supplied = server::ResolveCacheDisk(
        Input("auto", "proof", xdg, std::nullopt, std::uint64_t{3} << 30, true),
        HealthyProbe());
    Expect(supplied.bytes == (std::uint64_t{3} << 30),
           "supplied --cache-disk-bytes kept");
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

  if (failures != 0) {
    std::cout << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "cache disk auto tests passed\n";
  return 0;
}
