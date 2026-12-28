#include "src/npu/platform_gate.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <system_error>

namespace superroc::npu {
namespace {

constexpr std::string_view kMarker = "strixhalopi-fp11";
constexpr unsigned kFixMajor = 1;
constexpr unsigned kFixMinor = 0;
constexpr unsigned kFixPatch = 0;
constexpr unsigned kFixBuild = 2;
constexpr std::string_view kFixSuffix = "b";

constexpr unsigned kPmfwFixMajor = 10;
constexpr unsigned kPmfwFixMinor = 100;
constexpr unsigned kPmfwFixPatch = 8;
constexpr unsigned kPmfwFixBuild = 0;

std::string ToLower(std::string_view text) {
  std::string out(text);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return out;
}

bool IsDigit(char c) {
  return c >= '0' && c <= '9';
}
bool IsHexDigit(char c) {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
         (c >= 'A' && c <= 'F');
}
bool IsSuffixChar(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

// Reads "1.0.0.2b" at `pos` and moves `pos` behind it.
bool ParseVersionToken(std::string_view text, std::size_t& pos,
                       AgesaVersion& out) {
  unsigned parts[4] = {0, 0, 0, 0};
  for (int i = 0; i < 4; ++i) {
    if (pos >= text.size() || !IsDigit(text[pos]))
      return false;
    unsigned value = 0;
    while (pos < text.size() && IsDigit(text[pos])) {
      value = value * 10 + static_cast<unsigned>(text[pos] - '0');
      ++pos;
    }
    parts[i] = value;
    if (i < 3) {
      if (pos >= text.size() || text[pos] != '.')
        return false;
      ++pos;
    }
  }
  std::string suffix;
  while (pos < text.size() && IsSuffixChar(text[pos])) {
    suffix.push_back(text[pos]);
    ++pos;
  }
  out.major = parts[0];
  out.minor = parts[1];
  out.patch = parts[2];
  out.build = parts[3];
  out.suffix = suffix;
  return true;
}

std::string ReadTextFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return "";
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::string_view Trimmed(std::string_view s) {
  std::size_t begin = 0;
  while (begin < s.size() &&
         std::isspace(static_cast<unsigned char>(s[begin])) != 0) {
    ++begin;
  }
  std::size_t end = s.size();
  while (end > begin &&
         std::isspace(static_cast<unsigned char>(s[end - 1])) != 0) {
    --end;
  }
  return s.substr(begin, end - begin);
}

std::string Trim(std::string_view s) {
  return std::string(Trimmed(s));
}

// Fills the facts that are still empty from lines of the form key=value (agesa,
// bios_version, bios_vendor). Everything else in the file is passed over.
void ApplyFactsFile(PlatformFacts* facts, const std::string& text) {
  constexpr std::size_t kMaxLine = 4096;
  std::size_t pos = 0;
  while (pos <= text.size()) {
    std::size_t end = text.find('\n', pos);
    if (end == std::string::npos)
      end = text.size();
    if (end - pos <= kMaxLine) {
      std::string line = Trim(text.substr(pos, end - pos));
      if (!line.empty() && line[0] != '#') {
        const std::size_t eq = line.find('=');
        if (eq != std::string::npos) {
          const std::string value = Trim(line.substr(eq + 1));
          const std::string key = Trim(line.substr(0, eq));
          if (key == "agesa" && facts->agesa.empty()) {
            facts->agesa = value;
          } else if (key == "bios_version" && facts->bios_version.empty()) {
            facts->bios_version = value;
          } else if (key == "bios_vendor" && facts->bios_vendor.empty()) {
            facts->bios_vendor = value;
          }
        }
      }
    }
    if (end == text.size())
      break;
    pos = end + 1;
  }
}

}  // namespace

std::optional<AgesaVersion> ParseAgesaVersion(std::string_view text) {
  const std::string lowered = ToLower(text);
  std::size_t mark = lowered.find(kMarker);
  if (mark == std::string::npos)
    return std::nullopt;
  std::size_t pos = mark + kMarker.size();
  while (pos < text.size() &&
         std::isspace(static_cast<unsigned char>(text[pos])) != 0) {
    ++pos;
  }
  AgesaVersion version;
  if (!ParseVersionToken(text, pos, version))
    return std::nullopt;
  return version;
}

bool AgesaCarriesFabricFix(const AgesaVersion& version) {
  const unsigned got[4] = {version.major, version.minor, version.patch,
                           version.build};
  const unsigned want[4] = {kFixMajor, kFixMinor, kFixPatch, kFixBuild};
  for (int i = 0; i < 4; ++i) {
    if (got[i] != want[i])
      return got[i] > want[i];
  }
  if (version.suffix.empty())
    return false;  // 1.0.0.2 < 1.0.0.2b
  return version.suffix >= kFixSuffix;
}

std::optional<PmfwVersion> ParsePmfwVersion(std::string_view text) {
  std::string_view digits = Trimmed(text);
  if (digits.size() >= 2 && digits[0] == '0' &&
      (digits[1] == 'x' || digits[1] == 'X')) {
    digits.remove_prefix(2);
  }
  if (digits.empty() || digits.size() > 8)
    return std::nullopt;
  std::uint32_t value = 0;
  for (char c : digits) {
    if (!IsHexDigit(c))
      return std::nullopt;
    unsigned nibble = 0;
    if (c >= '0' && c <= '9')
      nibble = static_cast<unsigned>(c - '0');
    else if (c >= 'a' && c <= 'f')
      nibble = static_cast<unsigned>(c - 'a') + 10u;
    else
      nibble = static_cast<unsigned>(c - 'A') + 10u;
    value = (value << 4) | nibble;
  }
  if (value < 0x01000000u)
    return std::nullopt;
  PmfwVersion version;
  version.major = (value >> 24) & 0xffu;
  version.minor = (value >> 16) & 0xffu;
  version.patch = (value >> 8) & 0xffu;
  version.build = value & 0xffu;
  return version;
}

bool PmfwCarriesFabricFix(const PmfwVersion& version) {
  const unsigned got[4] = {version.major, version.minor, version.patch,
                           version.build};
  const unsigned want[4] = {kPmfwFixMajor, kPmfwFixMinor, kPmfwFixPatch,
                            kPmfwFixBuild};
  for (int i = 0; i < 4; ++i) {
    if (got[i] != want[i])
      return got[i] > want[i];
  }
  return true;
}

OverlapVerdict MayOverlapNpuAndGpu(const PlatformFacts& facts) {
  const auto pmfw = ParsePmfwVersion(facts.pmfw);
  if (!pmfw.has_value())
    return OverlapVerdict::RefusedUnknownPmfw;
  if (!PmfwCarriesFabricFix(*pmfw))
    return OverlapVerdict::RefusedUnfixedPmfw;
  if (!facts.agesa.empty()) {
    const auto version = ParseAgesaVersion(facts.agesa);
    if (!version.has_value())
      return OverlapVerdict::RefusedUnknownPlatform;
    if (!AgesaCarriesFabricFix(*version))
      return OverlapVerdict::RefusedUnfixedAgesa;
  }
  if (!facts.npu_device_present)
    return OverlapVerdict::RefusedNoNpu;
  return OverlapVerdict::Allowed;
}

std::string VerdictExplanation(OverlapVerdict verdict) {
  switch (verdict) {
    case OverlapVerdict::Allowed:
      return "the NPU and the GPU may work together";
    case OverlapVerdict::RefusedNoNpu:
      return "there is no NPU, or no driver for it (/dev/accel/accel0)";
    case OverlapVerdict::RefusedUnfixedPmfw:
      return "this machine can freeze when the NPU and the GPU work together: "
             "its GPU power management firmware is older than 10.100.8.0, a "
             "BIOS update brings a newer one";
    case OverlapVerdict::RefusedUnfixedAgesa:
      return "this machine can freeze when the NPU and the GPU work together: "
             "its AGESA is older than StrixHaloPI-FP11 1.0.0.2b, a BIOS update "
             "brings a newer one";
    case OverlapVerdict::RefusedUnknownPmfw:
      return "the GPU's power management firmware version cannot be read "
             "(/sys/class/drm/card*/device/fw_version/smc_fw_version), so it "
             "is not known whether the NPU and the GPU may work together";
    case OverlapVerdict::RefusedUnknownPlatform:
      return "the AGESA version cannot be understood, so it is not known "
             "whether the NPU and the GPU may work together";
  }
  return "unknown platform";
}

std::string ExtractAgesaText(std::string_view bios_version_text,
                             std::string_view oem_text) {
  for (std::string_view source : {bios_version_text, oem_text}) {
    const std::string lowered = ToLower(source);
    const std::size_t mark = lowered.find(kMarker);
    if (mark == std::string::npos)
      continue;
    std::size_t pos = mark + kMarker.size();
    while (pos < source.size() &&
           std::isspace(static_cast<unsigned char>(source[pos])) != 0) {
      ++pos;
    }
    std::size_t end = pos;
    int dots = 0;
    while (end < source.size() &&
           (IsDigit(source[end]) || IsSuffixChar(source[end]) ||
            (source[end] == '.' && dots < 3))) {
      if (source[end] == '.')
        ++dots;
      ++end;
    }
    if (end > pos)
      return std::string(source.substr(mark, end - mark));
  }
  return "";
}

PlatformFacts ReadPlatformFacts(const PlatformFilePaths& paths) {
  PlatformFacts facts;
  facts.bios_version = Trim(ReadTextFile(paths.bios_version_path));
  facts.bios_vendor = Trim(ReadTextFile(paths.bios_vendor_path));
  facts.agesa =
      ExtractAgesaText(facts.bios_version, ReadTextFile(paths.dmi_table_path));
  if (facts.agesa.empty()) {
    ApplyFactsFile(&facts, ReadTextFile(paths.facts_file_path));
  }
  std::error_code ec;
  facts.npu_device_present = std::filesystem::exists(paths.accel_node_path, ec);
  if (ec)
    facts.npu_device_present = false;
  facts.pmfw = Trim(ReadTextFile(paths.smc_fw_path));
  // The GPU can be another card. Not for a path that the caller named.
  if (facts.pmfw.empty() &&
      paths.smc_fw_path == PlatformFilePaths{}.smc_fw_path) {
    for (int card = 1; card <= 7 && facts.pmfw.empty(); ++card) {
      facts.pmfw =
          Trim(ReadTextFile("/sys/class/drm/card" + std::to_string(card) +
                            "/device/fw_version/smc_fw_version"));
    }
  }
  return facts;
}

PlatformFacts ReadPlatformFacts() {
  return ReadPlatformFacts(PlatformFilePaths{});
}

}  // namespace superroc::npu
