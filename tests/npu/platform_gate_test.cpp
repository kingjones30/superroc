// The platform check on made-up files and texts: fixed, unfixed and unreadable
// firmware, and which source counts. CPU only.
#include "src/npu/platform_gate.hpp"

#include <unistd.h>

#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

using superroc::npu::AgesaVersion;
using superroc::npu::OverlapVerdict;
using superroc::npu::PlatformFacts;
using superroc::npu::PlatformFilePaths;
using superroc::npu::PmfwVersion;

namespace {

int g_failures = 0;

void Check(bool cond, const char* name, int line) {
  if (cond)
    return;
  ++g_failures;
  std::cerr << "FAIL " << name << " (line " << line << ")\n";
}
#define CHECK(cond) Check((cond), #cond, __LINE__)

// Private temp dir, removed on destruction. mkdtemp owns the unique name.
struct ScopedTempDir {
  std::string path;
  ScopedTempDir() {
    std::string tmpl =
        (std::filesystem::temp_directory_path() / "superroc_platform_XXXXXX")
            .string();
    if (::mkdtemp(tmpl.data()) != nullptr)
      path = tmpl;
  }
  ~ScopedTempDir() {
    if (!path.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  }
  std::string File(const std::string& name) const { return path + "/" + name; }
};

void WriteFile(const std::string& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary);
  out << text;
}

// All file paths point at fixtures; accel_node exists iff npu_present.
PlatformFilePaths FixturePaths(const ScopedTempDir& dir,
                               const std::string& facts_text, bool npu_present,
                               const std::string& bios_version,
                               const std::string& dmi) {
  WriteFile(dir.File("bios_version"), bios_version);
  WriteFile(dir.File("bios_vendor"), "Advanced Micro Devices, Inc.\n");
  WriteFile(dir.File("dmi"), dmi);
  WriteFile(dir.File("facts"), facts_text);
  WriteFile(dir.File("smc_fw"),
            std::string("0x0a640900") + std::string(1, char(10)));
  if (npu_present)
    WriteFile(dir.File("accel0"), "present\n");
  PlatformFilePaths paths;
  paths.bios_version_path = dir.File("bios_version");
  paths.bios_vendor_path = dir.File("bios_vendor");
  paths.dmi_table_path = dir.File("dmi");
  paths.accel_node_path = dir.File("accel0");
  paths.facts_file_path = dir.File("facts");
  paths.smc_fw_path = dir.File("smc_fw");
  return paths;
}

PlatformFacts FactsFor(std::string agesa, bool npu_present) {
  PlatformFacts facts;
  facts.agesa = std::move(agesa);
  facts.bios_vendor = "American Megatrends International, LLC.";
  facts.bios_version = "BIOS 1.12";
  facts.pmfw = "0x0a640900";
  facts.npu_device_present = npu_present;
  return facts;
}

// The same facts with an explicit PMFW version.
PlatformFacts FactsForPmfw(std::string agesa, bool npu_present,
                           std::string pmfw) {
  PlatformFacts facts = FactsFor(std::move(agesa), npu_present);
  facts.pmfw = std::move(pmfw);
  return facts;
}

constexpr const char* kAgesaFixed = "AGESA!V9 StrixHaloPI-FP11 1.0.0.2b";
constexpr const char* kAgesaOld = "AGESA!V9 StrixHaloPI-FP11 1.0.0.2";

void TestVerdicts() {
  using superroc::npu::MayOverlapNpuAndGpu;
  CHECK(MayOverlapNpuAndGpu(FactsFor(kAgesaFixed, true)) ==
        OverlapVerdict::Allowed);
  CHECK(MayOverlapNpuAndGpu(FactsFor(kAgesaOld, true)) ==
        OverlapVerdict::RefusedUnfixedAgesa);
}

void TestUnknownPlatform() {
  using superroc::npu::MayOverlapNpuAndGpu;
  // A readable but unparseable AGESA still refuses.
  CHECK(MayOverlapNpuAndGpu(FactsFor("BIOS 1.12", true)) ==
        OverlapVerdict::RefusedUnknownPlatform);
  // One that cannot be read leaves the decision to the PMFW.
  CHECK(MayOverlapNpuAndGpu(FactsFor("", true)) == OverlapVerdict::Allowed);
  CHECK(MayOverlapNpuAndGpu(FactsFor("no version here", false)) ==
        OverlapVerdict::RefusedUnknownPlatform);
}

void TestComparisonEdges() {
  using superroc::npu::MayOverlapNpuAndGpu;
  // 1.0.0.10 beats 1.0.0.2b numerically: the suffix must not win over build.
  CHECK(MayOverlapNpuAndGpu(FactsFor("AGESA!V9 StrixHaloPI-FP11 1.0.0.10",
                                     true)) == OverlapVerdict::Allowed);
  CHECK(MayOverlapNpuAndGpu(FactsFor("AGESA!V9 StrixHaloPI-FP11 1.0.0.2c",
                                     true)) == OverlapVerdict::Allowed);
  CHECK(MayOverlapNpuAndGpu(FactsFor("AGESA!V9 StrixHaloPI-FP11 1.0.0.3",
                                     true)) == OverlapVerdict::Allowed);
  // "" < "b": bare 1.0.0.2 and an older suffix both refuse.
  CHECK(MayOverlapNpuAndGpu(
            FactsFor("AGESA!V9 StrixHaloPI-FP11 1.0.0.2a", true)) ==
        OverlapVerdict::RefusedUnfixedAgesa);
  CHECK(MayOverlapNpuAndGpu(
            FactsFor("AGESA!V9 StrixHaloPI-FP11 1.0.0.1", true)) ==
        OverlapVerdict::RefusedUnfixedAgesa);
}

void TestVerdictOrder() {
  using superroc::npu::MayOverlapNpuAndGpu;
  // Unfixed AGESA refuses even with no NPU: the age check comes first.
  CHECK(MayOverlapNpuAndGpu(FactsFor(kAgesaOld, false)) ==
        OverlapVerdict::RefusedUnfixedAgesa);
  // Fixed AGESA but no NPU: distinct refusal, not Allowed.
  CHECK(MayOverlapNpuAndGpu(FactsFor(kAgesaFixed, false)) ==
        OverlapVerdict::RefusedNoNpu);
}

void TestParse() {
  using superroc::npu::ParseAgesaVersion;
  auto fixed = ParseAgesaVersion(kAgesaFixed);
  CHECK(fixed.has_value());
  CHECK(fixed->major == 1 && fixed->minor == 0 && fixed->patch == 0 &&
        fixed->build == 2);
  CHECK(fixed->suffix == "b");
  auto plain = ParseAgesaVersion(kAgesaOld);
  CHECK(plain.has_value() && plain->suffix.empty());
  CHECK(!ParseAgesaVersion("BIOS 1.12").has_value());
  CHECK(!ParseAgesaVersion("").has_value());
  CHECK(!ParseAgesaVersion("StrixHaloPI-FP11").has_value());
}

void TestExtract() {
  using superroc::npu::ExtractAgesaText;
  // bios_version wins when it carries the token (one machine's layout).
  CHECK(ExtractAgesaText(kAgesaFixed, "Default string") ==
        "StrixHaloPI-FP11 1.0.0.2b");
  // Otherwise the OEM/dmidecode text supplies it (another machine's layout).
  const std::string oem =
      "\tString 1: Default string\n"
      "\tReference 0x0000 Offset 0x05\n"
      "\tString: AGESA!V9 StrixHaloPI-FP11 1.0.0.2\n"
      "\tValue: 0x00000000\n";
  CHECK(ExtractAgesaText("BIOS 1.12", oem) == "StrixHaloPI-FP11 1.0.0.2");
  CHECK(ExtractAgesaText("BIOS 1.12", "Default string").empty());
}

void TestFactsFileParsedWhenDmiIsEmpty() {
  using superroc::npu::MayOverlapNpuAndGpu;
  using superroc::npu::ReadPlatformFacts;
  // Halo as a seat sees it: bios_version carries no token and the DMI
  // table is unreadable (empty fixture). The file supplies the fixed
  // AGESA, so the gate allows.
  ScopedTempDir dir;
  CHECK(!dir.path.empty());
  const PlatformFilePaths paths =
      FixturePaths(dir,
                   "agesa=StrixHaloPI-FP11 1.0.0.2b\n"
                   "bios_version=03.03\n"
                   "bios_vendor=Advanced Micro Devices, Inc.\n",
                   /*npu_present=*/true, "03.03\n", "no marker here");
  const PlatformFacts facts = ReadPlatformFacts(paths);
  CHECK(facts.agesa == "StrixHaloPI-FP11 1.0.0.2b");
  CHECK(MayOverlapNpuAndGpu(facts) == OverlapVerdict::Allowed);
}

void TestDmiWinsWhenBothPresent() {
  using superroc::npu::MayOverlapNpuAndGpu;
  using superroc::npu::ReadPlatformFacts;
  // The DMI names the fixed AGESA while the file claims an older one:
  // the DMI verdict stands (Allowed), the file is ignored.
  ScopedTempDir dir;
  CHECK(!dir.path.empty());
  const PlatformFilePaths paths = FixturePaths(
      dir, "agesa=StrixHaloPI-FP11 1.0.0.1\n", /*npu_present=*/true,
      "AGESA!V9 StrixHaloPI-FP11 1.0.0.2b\n", "unused");
  const PlatformFacts facts = ReadPlatformFacts(paths);
  CHECK(facts.agesa == "StrixHaloPI-FP11 1.0.0.2b");
  CHECK(MayOverlapNpuAndGpu(facts) == OverlapVerdict::Allowed);
}

void TestFactsFileCannotOverrideUnfixedDmi() {
  using superroc::npu::MayOverlapNpuAndGpu;
  using superroc::npu::ReadPlatformFacts;
  // The DMI names an AGESA that lacks the fix while the file claims the
  // fixed one: the refusal stands, the file is ignored.
  ScopedTempDir dir;
  CHECK(!dir.path.empty());
  const PlatformFilePaths paths = FixturePaths(
      dir, "agesa=StrixHaloPI-FP11 1.0.0.2b\n", /*npu_present=*/true,
      "BIOS 1.12\n", "String: AGESA!V9 StrixHaloPI-FP11 1.0.0.2\n");
  const PlatformFacts facts = ReadPlatformFacts(paths);
  CHECK(facts.agesa == "StrixHaloPI-FP11 1.0.0.2");
  CHECK(MayOverlapNpuAndGpu(facts) == OverlapVerdict::RefusedUnfixedAgesa);
}

void TestMissingFactsFileFailsClosed() {
  using superroc::npu::MayOverlapNpuAndGpu;
  using superroc::npu::ReadPlatformFacts;
  // No DMI text and no file: the AGESA stays empty. The gate no longer
  // refuses on an empty AGESA alone (without root the DMI table is
  // unreadable), so the PMFW decides: with the fixed PMFW of the fixture
  // and a present device the verdict is Allowed.
  ScopedTempDir dir;
  CHECK(!dir.path.empty());
  PlatformFilePaths paths = FixturePaths(dir, "", /*npu_present=*/true,
                                         "BIOS 1.12\n", "no marker here");
  std::error_code ec;
  std::filesystem::remove(dir.File("facts"), ec);
  const PlatformFacts facts = ReadPlatformFacts(paths);
  CHECK(facts.agesa.empty());
  CHECK(facts.pmfw == "0x0a640900");
  CHECK(MayOverlapNpuAndGpu(facts) == OverlapVerdict::Allowed);
}

void TestMalformedFactsFileFailsClosed() {
  using superroc::npu::MayOverlapNpuAndGpu;
  using superroc::npu::ReadPlatformFacts;
  // Garbage lines, unknown keys and comments parse to nothing: the AGESA
  // stays empty and the PMFW decides (Allowed with the fixture PMFW).
  ScopedTempDir dir;
  CHECK(!dir.path.empty());
  const PlatformFilePaths paths =
      FixturePaths(dir,
                   "# helper wrote this?\n"
                   "not a key value line\n"
                   "firmware=StrixHaloPI-FP11 1.0.0.2b\n"
                   "agesa\n",
                   /*npu_present=*/true, "BIOS 1.12\n", "no marker here");
  const PlatformFacts facts = ReadPlatformFacts(paths);
  CHECK(facts.agesa.empty());
  CHECK(MayOverlapNpuAndGpu(facts) == OverlapVerdict::Allowed);
}

void TestExplanationsNameTheHazard() {
  using superroc::npu::VerdictExplanation;
  for (OverlapVerdict v : {OverlapVerdict::RefusedUnfixedAgesa,
                           OverlapVerdict::RefusedUnfixedPmfw}) {
    const std::string text = VerdictExplanation(v);
    CHECK(text.find("can freeze") != std::string::npos);
    CHECK(text.find("BIOS update") != std::string::npos);
  }
  CHECK(VerdictExplanation(OverlapVerdict::RefusedUnfixedAgesa)
            .find("1.0.0.2b") != std::string::npos);
}

// The GPU power-management firmware version: "0x0a640900" is 10.100.9.0.
void TestPmfwParse() {
  using superroc::npu::ParsePmfwVersion;
  auto v = ParsePmfwVersion("0x0a640900");
  CHECK(v.has_value());
  CHECK(v->major == 10 && v->minor == 100 && v->patch == 9 && v->build == 0);
  auto w = ParsePmfwVersion("0a640800");
  CHECK(w.has_value());
  CHECK(w->major == 10 && w->minor == 100 && w->patch == 8 && w->build == 0);
  auto x =
      ParsePmfwVersion(std::string("  0x0A641000") + std::string(1, char(10)));
  CHECK(x.has_value());
  CHECK(x->major == 10 && x->minor == 100 && x->patch == 16 && x->build == 0);
  // Anything else is not a version.
  CHECK(!ParsePmfwVersion("").has_value());
  CHECK(!ParsePmfwVersion("0x").has_value());
  CHECK(!ParsePmfwVersion("abc").has_value());
  CHECK(!ParsePmfwVersion("0x1234567890").has_value());
}

// 10.100.8.0 is the first power-management firmware with the fix.
void TestPmfwCarriesFix() {
  using superroc::npu::ParsePmfwVersion;
  using superroc::npu::PmfwCarriesFabricFix;
  CHECK(PmfwCarriesFabricFix(*ParsePmfwVersion("0x0a640800")));
  CHECK(PmfwCarriesFabricFix(*ParsePmfwVersion("0x0a640900")));
  CHECK(PmfwCarriesFabricFix(*ParsePmfwVersion("0x0a641000")));
  CHECK(!PmfwCarriesFabricFix(*ParsePmfwVersion("0x0a640600")));
  CHECK(!PmfwCarriesFabricFix(*ParsePmfwVersion("0x09641000")));
  PmfwVersion empty;
  CHECK(!PmfwCarriesFabricFix(empty));
}

// The PMFW decides first, then the AGESA (when readable), then the device.
void TestPmfwVerdicts() {
  using superroc::npu::MayOverlapNpuAndGpu;
  CHECK(MayOverlapNpuAndGpu(
            FactsForPmfw("StrixHaloPI-FP11 1.0.0.2b", true, "0x0a640900")) ==
        OverlapVerdict::Allowed);
  CHECK(MayOverlapNpuAndGpu(
            FactsForPmfw("StrixHaloPI-FP11 1.0.0.2b", true, "0x0a640600")) ==
        OverlapVerdict::RefusedUnfixedPmfw);
  // An unreadable PMFW refuses before anything else is looked at.
  CHECK(MayOverlapNpuAndGpu(
            FactsForPmfw("StrixHaloPI-FP11 1.0.0.2b", true, "")) ==
        OverlapVerdict::RefusedUnknownPmfw);
  // The oldest firmware that carries the fix, with no readable AGESA.
  CHECK(MayOverlapNpuAndGpu(FactsForPmfw("", true, "0x0a640800")) ==
        OverlapVerdict::Allowed);
  // A readable but unfixed AGESA still refuses.
  CHECK(MayOverlapNpuAndGpu(
            FactsForPmfw("StrixHaloPI-FP11 1.0.0.2", true, "0x0a640900")) ==
        OverlapVerdict::RefusedUnfixedAgesa);
  CHECK(MayOverlapNpuAndGpu(
            FactsForPmfw("StrixHaloPI-FP11 1.0.0.2e", true, "0x0a641000")) ==
        OverlapVerdict::Allowed);
  // A readable but unparseable AGESA refuses.
  CHECK(MayOverlapNpuAndGpu(FactsForPmfw("garbage", true, "0x0a640900")) ==
        OverlapVerdict::RefusedUnknownPlatform);
  // A fixed platform without an NPU device refuses.
  CHECK(MayOverlapNpuAndGpu(
            FactsForPmfw("StrixHaloPI-FP11 1.0.0.2b", false, "0x0a640900")) ==
        OverlapVerdict::RefusedNoNpu);
  // The PMFW check comes before the AGESA check: an old firmware with an
  // unfixed AGESA still reports the firmware.
  CHECK(MayOverlapNpuAndGpu(
            FactsForPmfw("StrixHaloPI-FP11 1.0.0.2", true, "0x0a640600")) ==
        OverlapVerdict::RefusedUnfixedPmfw);
}

// The PMFW version is read from its file; an unreadable file leaves it
// unknown. The fallback to the other cards (card1..card7) runs only for the
// default firmware path, so an injected path never reaches the real sysfs
// and the unknown case stays unknown.
void TestPmfwReadFromFile() {
  using superroc::npu::MayOverlapNpuAndGpu;
  using superroc::npu::ReadPlatformFacts;
  ScopedTempDir dir;
  CHECK(!dir.path.empty());
  PlatformFilePaths paths =
      FixturePaths(dir, "agesa=StrixHaloPI-FP11 1.0.0.2b\n",
                   /*npu_present=*/true, "BIOS 1.12\n", "no marker here");
  const PlatformFacts facts = ReadPlatformFacts(paths);
  CHECK(facts.pmfw == "0x0a640900");
  CHECK(MayOverlapNpuAndGpu(facts) == OverlapVerdict::Allowed);
  paths.smc_fw_path = dir.File("smc_fw_absent");
  const PlatformFacts unknown = ReadPlatformFacts(paths);
  CHECK(unknown.pmfw.empty());
  CHECK(MayOverlapNpuAndGpu(unknown) == OverlapVerdict::RefusedUnknownPmfw);
}

void TestPmfwExplanations() {
  using superroc::npu::VerdictExplanation;
  const std::string unfixed =
      VerdictExplanation(OverlapVerdict::RefusedUnfixedPmfw);
  CHECK(unfixed.find("10.100.8.0") != std::string::npos);
  CHECK(unfixed.find("BIOS") != std::string::npos);
  const std::string unknown =
      VerdictExplanation(OverlapVerdict::RefusedUnknownPmfw);
  CHECK(unknown.find("smc_fw_version") != std::string::npos);
}

}  // namespace

int main() {
  TestVerdicts();
  TestUnknownPlatform();
  TestComparisonEdges();
  TestVerdictOrder();
  TestParse();
  TestExtract();
  TestFactsFileParsedWhenDmiIsEmpty();
  TestDmiWinsWhenBothPresent();
  TestFactsFileCannotOverrideUnfixedDmi();
  TestMissingFactsFileFailsClosed();
  TestMalformedFactsFileFailsClosed();
  TestExplanationsNameTheHazard();
  TestPmfwParse();
  TestPmfwCarriesFix();
  TestPmfwVerdicts();
  TestPmfwReadFromFile();
  TestPmfwExplanations();
  if (g_failures == 0) {
    std::cout << "platform_gate_test: all checks passed\n";
    return 0;
  }
  std::cerr << "platform_gate_test: " << g_failures << " checks failed\n";
  return 1;
}
