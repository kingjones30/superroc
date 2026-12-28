// May the NPU and the GPU of this machine work at the same time?
//
// On Strix Halo with older firmware the two together can trip a fault in the
// data fabric that freezes the whole machine. AMD fixed it in the GPU's power
// management firmware (PMFW) 10.100.8.0 and in the BIOS component AGESA
// StrixHaloPI-FP11 1.0.0.2b. The NPU is used only where the fix is known to be
// there; what cannot be read counts as not fixed.
#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace superroc::npu {

// What the machine says about itself; empty where nothing could be read.
struct PlatformFacts {
  // For example "StrixHaloPI-FP11 1.0.0.2b".
  std::string agesa;
  std::string bios_vendor;
  std::string bios_version;
  // For example "0x0a640900", which is 10.100.9.0.
  std::string pmfw;
  bool npu_device_present = false;
};

enum class OverlapVerdict {
  Allowed,
  RefusedUnfixedAgesa,
  RefusedNoNpu,
  RefusedUnknownPlatform,
  RefusedUnfixedPmfw,
  RefusedUnknownPmfw,
};

struct PmfwVersion {
  unsigned major = 0;
  unsigned minor = 0;
  unsigned patch = 0;
  unsigned build = 0;
};

// One to eight hexadecimal digits, with or without 0x, one byte for each part
// of the version. Nothing else is a version, and neither is one whose first
// part is zero.
std::optional<PmfwVersion> ParsePmfwVersion(std::string_view text);
bool PmfwCarriesFabricFix(const PmfwVersion& version);

// Four numbers and letters behind them ("" < "b" < "c").
struct AgesaVersion {
  unsigned major = 0;
  unsigned minor = 0;
  unsigned patch = 0;
  unsigned build = 0;
  std::string suffix;
};

// The version behind the first "StrixHaloPI-FP11" of a text, in any case.
std::optional<AgesaVersion> ParseAgesaVersion(std::string_view text);
bool AgesaCarriesFabricFix(const AgesaVersion& version);

// Allowed needs a fixed PMFW and an NPU. An AGESA that can be read must be a
// fixed one too; that it cannot be read is normal, only root can.
OverlapVerdict MayOverlapNpuAndGpu(const PlatformFacts& facts);

// The reason for the user, one sentence.
std::string VerdictExplanation(OverlapVerdict verdict);

// "StrixHaloPI-FP11 <version>" out of the BIOS version or, when it is not
// there, out of the OEM strings; "" when it is in neither.
std::string ExtractAgesaText(std::string_view bios_version_text,
                             std::string_view oem_text);

// Where the facts are read from. The tests name files of their own.
struct PlatformFilePaths {
  std::string bios_version_path = "/sys/class/dmi/id/bios_version";
  std::string bios_vendor_path = "/sys/class/dmi/id/bios_vendor";
  std::string dmi_table_path = "/sys/firmware/dmi/tables/DMI";
  std::string accel_node_path = "/dev/accel/accel0";
  std::string smc_fw_path =
      "/sys/class/drm/card0/device/fw_version/smc_fw_version";
  // Written by root for everybody else (tools/npu/superroc-platform-facts). It
  // counts only while the DMI table cannot be read.
  std::string facts_file_path = "/run/superroc/platform-facts";
};

PlatformFacts ReadPlatformFacts(const PlatformFilePaths& paths);
PlatformFacts ReadPlatformFacts();

}  // namespace superroc::npu
