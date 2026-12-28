#include "src/core/driver_memory.hpp"

#include <unistd.h>

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <string_view>
#include <system_error>

namespace superroc::core {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view kSuffix = ".gguf";
constexpr std::size_t kDigits = 5;
constexpr std::string_view kOf = "-of-";

bool AllDigits(std::string_view text) {
  return !text.empty() &&
         text.find_first_not_of("0123456789") == std::string_view::npos;
}

/// False when there is no such file.
bool Add(const fs::path& path, std::set<fs::path>& seen, std::uint64_t& sum) {
  std::error_code error;
  if (!fs::is_regular_file(path, error) || error)
    return false;
  const std::uint64_t bytes = fs::file_size(path, error);
  if (error)
    return false;
  const fs::path real = fs::canonical(path, error);
  if (!error && seen.insert(real).second)
    sum += bytes;
  return true;
}

}  // namespace

std::uint64_t ModelFileBytes(std::span<const char* const> args) {
  std::set<fs::path> seen;
  std::uint64_t sum = 0;
  for (const char* const argument : args) {
    if (argument == nullptr)
      continue;
    std::string_view text(argument);
    if (text.starts_with("--")) {
      const std::size_t equals = text.find('=');
      if (equals == std::string_view::npos)
        continue;
      text.remove_prefix(equals + 1);
    }
    if (!text.ends_with(kSuffix))
      continue;
    if (!Add(fs::path(text), seen, sum))
      continue;
    // NAME-00001-of-00004.gguf: the other parts lie beside it.
    const std::string_view name = text.substr(0, text.size() - kSuffix.size());
    constexpr std::size_t kTail = kDigits + kOf.size() + kDigits;
    if (name.size() <= kTail)
      continue;
    const std::string_view tail = name.substr(name.size() - kTail);
    const std::string_view count = tail.substr(kDigits + kOf.size());
    if (!AllDigits(tail.substr(0, kDigits)) ||
        tail.substr(kDigits, kOf.size()) != kOf || !AllDigits(count))
      continue;
    const std::string head(name.substr(0, name.size() - kTail));
    const int parts = std::stoi(std::string(count));
    for (int part = 1; part <= parts; ++part) {
      std::string number = std::to_string(part);
      number.insert(0, kDigits - number.size(), '0');
      std::string sibling = head + number;
      sibling.append(kOf).append(count).append(kSuffix);
      // Without this part the set does not load anyway.
      if (!Add(fs::path(sibling), seen, sum))
        break;
    }
  }
  return sum;
}

std::uint64_t DriverMemoryLimit(const std::string& path) {
  std::ifstream file(path);
  std::uint64_t pages = 0;
  if (!(file >> pages))
    return 0;
  const auto page = static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));
  if (pages > std::numeric_limits<std::uint64_t>::max() / page)
    return std::numeric_limits<std::uint64_t>::max();
  return pages * page;
}

}  // namespace superroc::core
