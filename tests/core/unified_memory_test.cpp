// UnifiedFreeBytes and the card reader for shared graphics memory.

#include "src/core/unified_memory.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>

namespace {

using superroc::core::ReadVramInfo;
using superroc::core::UnifiedFreeBytes;
using superroc::core::VramInfo;

constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;
constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;

int failures = 0;

void Expect(bool value, const char* what) {
  if (!value) {
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
  }
}

void TestShareAndHost() {
  // A 512 MiB card share, 99 GB from the driver, 60 GB free on the host.
  Expect(UnifiedFreeBytes(99 * kGiB, 512 * kMiB, 0, 60 * kGiB) ==
             60 * kGiB + 512 * kMiB,
         "small share plus host memory, bounded by the driver");
  Expect(UnifiedFreeBytes(99 * kGiB, 512 * kMiB, 0, 60 * kGiB) < 61 * kGiB,
         "about 60 GB");
  // A 96 GB share with 10 GB used, 80 GB from the driver, 20 GB on host.
  Expect(
      UnifiedFreeBytes(80 * kGiB, 96 * kGiB, 10 * kGiB, 20 * kGiB) == 80 * kGiB,
      "large share stays usable past host memory");
}

void TestMissing() {
  Expect(UnifiedFreeBytes(80 * kGiB, std::nullopt, 10 * kGiB, 20 * kGiB) ==
             80 * kGiB,
         "missing total keeps the driver figure");
  Expect(UnifiedFreeBytes(80 * kGiB, 96 * kGiB, std::nullopt, 20 * kGiB) ==
             80 * kGiB,
         "missing used keeps the driver figure");
  Expect(UnifiedFreeBytes(80 * kGiB, 96 * kGiB, 10 * kGiB, std::nullopt) ==
             80 * kGiB,
         "missing host memory keeps the driver figure");
}

void TestUsedPastTotal() {
  Expect(
      UnifiedFreeBytes(99 * kGiB, 10 * kGiB, 20 * kGiB, 5 * kGiB) == 5 * kGiB,
      "used past total leaves host memory only");
}

void TestOverflow() {
  const auto max = std::numeric_limits<std::uint64_t>::max();
  Expect(UnifiedFreeBytes(7 * kGiB, max, 0, kGiB) == 7 * kGiB,
         "a full share plus host memory saturates");
  Expect(UnifiedFreeBytes(80 * kGiB, 96 * kGiB, 0, max) == 80 * kGiB,
         "a full host figure saturates");
}

void WriteFile(const std::filesystem::path& path, std::string_view text) {
  std::ofstream file(path);
  file << text;
}

// One card folder with a device link to a folder of its own. The mem files
// live in that folder when `with_files` is set.
void MakeCard(const std::filesystem::path& root, std::string_view card,
              std::string_view pci, bool with_files, std::uint64_t total,
              std::uint64_t used) {
  const auto target = root / "devices" / pci;
  std::filesystem::create_directories(target);
  if (with_files) {
    WriteFile(target / "mem_info_vram_total", std::to_string(total) + "\n");
    WriteFile(target / "mem_info_vram_used", std::to_string(used) + "\n");
  }
  const auto link = root / "class" / "drm" / card / "device";
  std::filesystem::create_directories(link.parent_path());
  std::filesystem::create_directory_symlink(target, link);
}

std::filesystem::path MakeRoot() {
  std::string path =
      (std::filesystem::temp_directory_path() / "unified_test_XXXXXX").string();
  if (::mkdtemp(path.data()) == nullptr)
    std::abort();
  return path;
}

void TestReaderOneCard() {
  const auto root = MakeRoot();
  MakeCard(root, "card0", "0000:c1:00.0", true, 96 * kGiB, 10 * kGiB);
  const auto info = ReadVramInfo(root);
  Expect(info.has_value() && info->vram_total == 96 * kGiB &&
             info->vram_used == 10 * kGiB,
         "one card is used without an address");
  std::error_code error;
  std::filesystem::remove_all(root, error);
}

void TestReaderAddress() {
  const auto root = MakeRoot();
  MakeCard(root, "card0", "0000:aa:00.0", true, kGiB, 0);
  MakeCard(root, "card1", "0000:c1:00.0", true, 96 * kGiB, 10 * kGiB);
  const auto info = ReadVramInfo(root, "0000:c1:00.0");
  Expect(info.has_value() && info->vram_total == 96 * kGiB &&
             info->vram_used == 10 * kGiB,
         "the address picks its card");
  Expect(!ReadVramInfo(root).has_value(), "two cards need an address");
  Expect(!ReadVramInfo(root, "0000:zz:00.0").has_value(),
         "an unknown address matches nothing");
  std::error_code error;
  std::filesystem::remove_all(root, error);
}

void TestReaderMissingFiles() {
  const auto root = MakeRoot();
  MakeCard(root, "card0", "0000:c1:00.0", false, 0, 0);
  Expect(!ReadVramInfo(root).has_value(), "a card without files is nothing");
  Expect(!ReadVramInfo(root, "0000:c1:00.0").has_value(),
         "an address without files is nothing");
  std::error_code error;
  std::filesystem::remove_all(root, error);
}

void TestReaderOneOfTwoHasFiles() {
  const auto root = MakeRoot();
  MakeCard(root, "card0", "0000:aa:00.0", false, 0, 0);
  MakeCard(root, "card1", "0000:c1:00.0", true, 96 * kGiB, 10 * kGiB);
  const auto info = ReadVramInfo(root);
  Expect(info.has_value() && info->vram_total == 96 * kGiB,
         "the one card with files is used");
  std::error_code error;
  std::filesystem::remove_all(root, error);
}

}  // namespace

int main() {
  TestShareAndHost();
  TestMissing();
  TestUsedPastTotal();
  TestOverflow();
  TestReaderOneCard();
  TestReaderAddress();
  TestReaderMissingFiles();
  TestReaderOneOfTwoHasFiles();
  if (failures == 0)
    std::puts("unified_memory_test: ok");
  return failures == 0 ? 0 : 1;
}
