#include "src/core/hip/detail/fat_binary.hpp"

#include <algorithm>
#include <cstring>
#include <string>

#if defined(__linux__)
#include <elf.h>
#include <link.h>

#include <fstream>
#include <vector>
#endif

namespace superroc::hip::detail {
namespace {

constexpr std::string_view kMagic = "__CLANG_OFFLOAD_BUNDLE__";
constexpr std::size_t kPage = 4096;  // the linker aligns every bundle to it

std::uint64_t Word(std::span<const std::uint8_t> bytes, std::size_t at) {
  std::uint64_t value = 0;
  std::memcpy(&value, bytes.data() + at, sizeof(value));
  return value;
}

/// "hipv4-amdgcn-amd-amdhsa--gfx1151" and the same with ":xnack-" behind it.
bool IsFor(std::string_view id, std::string_view arch) {
  const auto at = id.rfind("--");
  if (at == std::string_view::npos)
    return false;
  id.remove_prefix(at + 2);
  return id.substr(0, id.find(':')) == arch;
}

}  // namespace

std::size_t ForEachCodeObject(std::span<const std::uint8_t> section,
                              std::string_view arch,
                              const CodeObjectVisitor& visit) {
  std::size_t found = 0;
  std::size_t at = 0;
  while (at < section.size()) {
    const auto rest = section.subspan(at);
    std::uint64_t end = 0;
    if (rest.size() >= kMagic.size() + 8 &&
        std::memcmp(rest.data(), kMagic.data(), kMagic.size()) == 0) {
      const std::uint64_t count = Word(rest, kMagic.size());
      std::size_t head = kMagic.size() + 8;
      for (std::uint64_t i = 0; i < count && rest.size() - head >= 24; ++i) {
        const std::uint64_t offset = Word(rest, head);
        const std::uint64_t size = Word(rest, head + 8);
        const std::uint64_t length = Word(rest, head + 16);
        head += 24;
        if (length > rest.size() - head)
          break;
        const std::string_view id(
            reinterpret_cast<const char*>(rest.data() + head), length);
        head += length;
        if (offset > rest.size() || size > rest.size() - offset)
          continue;
        end = std::max(end, offset + size);
        if (size != 0 && IsFor(id, arch)) {
          visit(rest.subspan(offset, size));
          ++found;
        }
      }
    }
    // The next bundle starts on a page of its own.
    at += (std::max<std::uint64_t>(end, 1) + kPage - 1) / kPage * kPage;
  }
  return found;
}

std::span<const std::uint8_t> OwnFatBinary() {
#if defined(__linux__)
  std::ifstream file("/proc/self/exe", std::ios::binary);
  Elf64_Ehdr head{};
  if (!file.read(reinterpret_cast<char*>(&head), sizeof(head)) ||
      std::memcmp(head.e_ident, ELFMAG, SELFMAG) != 0 ||
      head.e_shentsize != sizeof(Elf64_Shdr) || head.e_shnum == 0 ||
      head.e_shstrndx >= head.e_shnum)
    return {};
  std::vector<Elf64_Shdr> sections(head.e_shnum);
  file.seekg(static_cast<std::streamoff>(head.e_shoff));
  if (!file.read(
          reinterpret_cast<char*>(sections.data()),
          static_cast<std::streamsize>(sections.size() * sizeof(Elf64_Shdr))))
    return {};
  const auto& names = sections[head.e_shstrndx];
  if (names.sh_size > (1U << 20))
    return {};
  std::string text(names.sh_size, '\0');
  file.seekg(static_cast<std::streamoff>(names.sh_offset));
  if (!file.read(text.data(), static_cast<std::streamsize>(text.size())))
    return {};
  for (const auto& section : sections) {
    if (section.sh_name >= text.size() ||
        std::strcmp(text.c_str() + section.sh_name, ".hip_fatbin") != 0 ||
        (section.sh_flags & SHF_ALLOC) == 0)
      continue;
    // The program itself is the first entry of the loader's list.
    std::uintptr_t base = 0;
    (void)dl_iterate_phdr(
        [](dl_phdr_info* info, std::size_t, void* out) {
          *static_cast<std::uintptr_t*>(out) = info->dlpi_addr;
          return 1;
        },
        &base);
    return {reinterpret_cast<const std::uint8_t*>(base + section.sh_addr),
            section.sh_size};
  }
#endif
  return {};
}

}  // namespace superroc::hip::detail
