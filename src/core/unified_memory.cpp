#include "src/core/unified_memory.hpp"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#include "src/core/host_memory.hpp"

namespace superroc::core {
namespace {

// Reads one mem_info file. Nothing when the file is missing or malformed.
std::optional<std::uint64_t> ReadUintFile(const std::filesystem::path& path) {
  std::ifstream file(path);
  if (!file.is_open())
    return std::nullopt;
  std::string text((std::istreambuf_iterator<char>(file)),
                   std::istreambuf_iterator<char>());
  const auto* first = text.data();
  const auto* last = first + text.size();
  while (first != last &&
         (*first == ' ' || *first == '\t' || *first == '\r' || *first == '\n'))
    ++first;
  std::uint64_t value = 0;
  const auto [end, error] = std::from_chars(first, last, value);
  if (error != std::errc{})
    return std::nullopt;
  for (const auto* at = end; at != last; ++at) {
    if (*at != ' ' && *at != '\t' && *at != '\r' && *at != '\n')
      return std::nullopt;
  }
  return value;
}

// The text the device link points at, or the link path itself when it is not
// a link. The address matches when this text ends with it.
std::string DeviceLinkText(const std::filesystem::path& device_dir) {
  std::error_code error;
  const auto target = std::filesystem::read_symlink(device_dir, error);
  if (!error)
    return target.string();
  return device_dir.string();
}

bool EndsWith(std::string_view text, std::string_view suffix) {
  return text.size() >= suffix.size() &&
         text.substr(text.size() - suffix.size()) == suffix;
}

}  // namespace

std::uint64_t UnifiedFreeBytes(std::uint64_t device_free,
                               std::optional<std::uint64_t> vram_total,
                               std::optional<std::uint64_t> vram_used,
                               std::optional<std::uint64_t> host_available) {
  if (!vram_total.has_value() || !vram_used.has_value() ||
      !host_available.has_value())
    return device_free;
  const std::uint64_t local =
      *vram_total > *vram_used ? *vram_total - *vram_used : 0;
  const std::uint64_t sum =
      local > std::numeric_limits<std::uint64_t>::max() - *host_available
          ? std::numeric_limits<std::uint64_t>::max()
          : local + *host_available;
  return std::min(device_free, sum);
}

std::optional<VramInfo> ReadVramInfo(
    const std::filesystem::path& sys_root,
    std::optional<std::string_view> pci_address) {
  const auto drm = sys_root / "class" / "drm";
  std::error_code error;
  if (!std::filesystem::is_directory(drm, error))
    return std::nullopt;
  std::vector<std::filesystem::path> cards;
  for (const auto& entry : std::filesystem::directory_iterator(drm, error)) {
    const std::string name = entry.path().filename().string();
    if (!name.starts_with("card") || name.find('-') != std::string::npos)
      continue;
    cards.push_back(entry.path());
  }
  std::sort(cards.begin(), cards.end());
  std::vector<VramInfo> matches;
  std::optional<VramInfo> single;
  std::size_t found = 0;
  for (const auto& card : cards) {
    const auto device_dir = card / "device";
    const auto total = ReadUintFile(device_dir / "mem_info_vram_total");
    const auto used = ReadUintFile(device_dir / "mem_info_vram_used");
    if (!total.has_value() || !used.has_value())
      continue;
    ++found;
    single = VramInfo{.vram_total = *total, .vram_used = *used};
    if (pci_address.has_value() &&
        EndsWith(DeviceLinkText(device_dir), *pci_address)) {
      matches.push_back(*single);
    }
  }
  if (pci_address.has_value())
    return matches.size() == 1 ? std::optional<VramInfo>(matches.front())
                               : std::nullopt;
  return found == 1 ? single : std::nullopt;
}

std::optional<std::uint64_t> SharedMemoryFreeBytes(
    std::uint64_t device_free, std::string_view pci_address) {
  const auto read = [](const char* path) {
    std::ostringstream text;
    text << std::ifstream(path).rdbuf();
    return text.str();
  };
  auto host = MeminfoAvailableBytes(read("/proc/meminfo"));
  if (host.has_value())
    host = CgroupAvailableBytes("/sys/fs/cgroup", read("/proc/self/cgroup"),
                                *host);
  const auto vram = ReadVramInfo(
      "/sys", pci_address.empty() ? std::nullopt : std::optional(pci_address));
  if (!vram.has_value() || !host.has_value())
    return std::nullopt;
  return UnifiedFreeBytes(device_free, vram->vram_total, vram->vram_used, host);
}

}  // namespace superroc::core
