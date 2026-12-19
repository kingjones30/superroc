#include "src/cli/serve/cache_disk_auto.hpp"

#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>

namespace superroc::server {
namespace {

/// The automatic budget when --cache-disk-bytes is not given.
constexpr std::uint64_t kAutoDefaultBytes = std::uint64_t{8} << 30;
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

}  // namespace

FsProbe ProbeCacheDiskDirectory(const std::string& directory) {
  FsProbe probe{
      .writable = false, .read_only = false, .total_bytes = 0, .free_bytes = 0};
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
    return CacheDiskAutoResult{.enabled = true,
                               .automatic = false,
                               .directory = input.arg,
                               .bytes = input.requested_bytes,
                               .reason = "ok"};
  }
  // Automatic: a per-model directory under the user cache dir.
  const std::string base =
      input.xdg_cache_home.has_value()
          ? *input.xdg_cache_home
          : (input.home.has_value() ? *input.home : "") + "/.cache";
  CacheDiskAutoResult result{
      .enabled = true,
      .automatic = true,
      .directory =
          base + "/superroc/kvcache/" + SanitizeModelId(input.model_id),
      .bytes = input.bytes_supplied ? input.requested_bytes : kAutoDefaultBytes,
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
  const std::uint64_t room = fs.free_bytes > floor ? fs.free_bytes - floor : 0;
  if (room < result.bytes) {
    result.bytes = room;
  }
  if (result.bytes < kAutoMinimumBytes) {
    result.enabled = false;
    result.reason = "low_space";
    return result;
  }
  return result;
}

}  // namespace superroc::server
