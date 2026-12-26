#include "src/core/diagnostics/system_inventory.h"

#include <sys/utsname.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

#include "src/core/diagnostics/fingerprint.h"
#include "src/core/diagnostics/linux_sysfs.h"
#include "src/core/diagnostics/report.h"

namespace {

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << "\n";
    std::exit(1);
  }
}

void WriteFile(const std::filesystem::path& path, std::string_view content) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream file(path, std::ios::binary);
  Expect(file.is_open(), "fake file opens for writing");
  file << content;
}

std::filesystem::path MakeRoot() {
  static unsigned counter = 0;
  const auto base = std::filesystem::temp_directory_path() /
                    ("superroc_inventory_test_" + std::to_string(::getpid()) +
                     "_" + std::to_string(counter++));
  std::error_code ec;
  std::filesystem::remove_all(base, ec);
  std::filesystem::create_directories(base, ec);
  return base;
}

std::string HostMachine() {
  struct utsname info{};
  if (::uname(&info) != 0) {
    return {};
  }
  return info.machine;
}

struct FakeRoots {
  std::filesystem::path base;
  std::filesystem::path sys;
  std::filesystem::path proc;
  std::filesystem::path rocm;

  FakeRoots()
      : base(MakeRoot()),
        sys(base / "sys"),
        proc(base / "proc"),
        rocm(base / "rocm") {}
  ~FakeRoots() {
    std::error_code ec;
    std::filesystem::remove_all(base, ec);
  }
  FakeRoots(const FakeRoots&) = delete;
  FakeRoots& operator=(const FakeRoots&) = delete;
};

void TestDetectedInventoryReadsTheGivenRoots() {
  FakeRoots roots;
  WriteFile(roots.proc / "cpuinfo",
            "processor\t: 0\n"
            "vendor_id\t: AuthenticAMD\n"
            "model name\t: Example CPU\n"
            "siblings\t: 32\n"
            "cpu cores\t: 16\n"
            "physical id\t: 0\n"
            "processor\t: 1\n"
            "physical id\t: 0\n");
  WriteFile(roots.proc / "meminfo",
            "MemTotal:        1000000 kB\n"
            "MemAvailable:     400000 kB\n"
            "MemFree:          300000 kB\n");
  const auto device = roots.sys / "class" / "drm" / "card0" / "device";
  WriteFile(device / "vendor", "0x1002\n");
  WriteFile(device / "device", "0x1586\n");
  WriteFile(device / "uevent",
            "DRIVER=amdgpu\n"
            "PCI_ID=1002:1586\n"
            "PCI_SLOT_NAME=0000:65:00.0\n");
  WriteFile(device / "power_dpm_force_performance_level", "auto\n");
  WriteFile(device / "hwmon" / "hwmon0" / "temp1_input", "45000\n");
  WriteFile(roots.rocm / ".info" / "version", "7.2.4\n");

  const auto inventory = superroc::diagnostics::CollectSystemInventory(
      superroc::diagnostics::LinuxSysfs(roots.sys, roots.proc, roots.rocm),
      /*probe_hip=*/false);

  Expect(inventory.cpu.model_name == "Example CPU", "CPU model from cpuinfo");
  Expect(inventory.cpu.vendor == "AuthenticAMD", "CPU vendor from cpuinfo");
  Expect(inventory.cpu.logical_cores == 32, "logical cores from cpuinfo");
  Expect(inventory.cpu.physical_cores == 16, "physical cores from cpuinfo");
  Expect(inventory.cpu.numa_nodes == 1, "NUMA nodes from physical ids");
  Expect(inventory.cpu.architecture == HostMachine(),
         "CPU architecture comes from uname");
  Expect(inventory.memory.total_bytes == 1000000ULL * 1024ULL,
         "total memory from meminfo");
  Expect(inventory.memory.available_bytes == 400000ULL * 1024ULL,
         "available memory from meminfo");
  Expect(inventory.memory.memory_type == "unknown",
         "memory type is not detected on this platform");
  Expect(inventory.gpu.architecture == "gfx1151",
         "GPU architecture from the PCI id");
  Expect(inventory.gpu.driver_name == "amdgpu", "GPU driver from uevent");
  Expect(inventory.gpu.pci_id == "1002:1586", "PCI id from uevent");
  Expect(inventory.gpu.pci_slot == "0000:65:00.0", "PCI slot from uevent");
  Expect(inventory.gpu.power_mode == "auto", "power mode from sysfs");
  Expect(inventory.gpu.availability == "available",
         "supported GPU is available");
  Expect(inventory.gpu.name == "unknown",
         "GPU name needs the device query, not a built-in model");
  Expect(inventory.gpu.compute_units == 0,
         "no device query leaves the CU count undetected");
  Expect(inventory.gpu.temperatures.count("edge_temperature_c") == 1,
         "hwmon temperature is read");
  Expect(inventory.toolchain.rocm_version == "7.2.4",
         "ROCm version from .info/version");
  Expect(inventory.toolchain.amdgpu_status == "loaded",
         "amdgpu status from the DRM driver");
  Expect(inventory.toolchain.kernel_release != "unknown",
         "kernel release comes from uname");
  Expect(inventory.toolchain.cxx_compiler != "unknown",
         "compiler comes from the build");
  Expect(inventory.toolchain.cpp_standard == "C++20",
         "C++ standard comes from the build");
  Expect(inventory.cpu.source == "/proc/cpuinfo", "CPU source is recorded");
  Expect(inventory.memory.source == "/proc/meminfo",
         "memory source is recorded");
  Expect(inventory.gpu.source == "/sys/class/drm", "GPU source is recorded");
}

void TestUndetectedFieldsAreUnknown() {
  FakeRoots roots;
  const auto inventory = superroc::diagnostics::CollectSystemInventory(
      superroc::diagnostics::LinuxSysfs(roots.sys, roots.proc, roots.rocm),
      /*probe_hip=*/false);

  Expect(inventory.cpu.model_name == "unknown", "no cpuinfo: model unknown");
  Expect(inventory.cpu.vendor == "unknown", "no cpuinfo: vendor unknown");
  Expect(inventory.cpu.logical_cores == 0, "no cpuinfo: cores undetected");
  Expect(inventory.cpu.source == "unknown", "no cpuinfo: source unknown");
  Expect(inventory.memory.total_bytes == 0, "no meminfo: memory undetected");
  Expect(inventory.memory.memory_type == "unknown", "memory type unknown");
  Expect(inventory.memory.source == "unknown", "no meminfo: source unknown");
  Expect(inventory.gpu.name == "unknown", "no GPU: name unknown");
  Expect(inventory.gpu.architecture == "unknown",
         "no GPU: architecture unknown");
  Expect(inventory.gpu.compute_units == 0, "no GPU: CU count undetected");
  Expect(inventory.gpu.driver_name == "unknown", "no GPU: driver unknown");
  Expect(inventory.gpu.pci_id == "unknown", "no GPU: PCI id unknown");
  Expect(inventory.gpu.power_mode == "unknown", "no GPU: power mode unknown");
  Expect(inventory.gpu.availability == "unknown",
         "no GPU: availability unknown");
  Expect(inventory.gpu.source == "unknown", "no GPU: source unknown");
  Expect(inventory.toolchain.rocm_version == "unknown",
         "no ROCm file: unknown");
  Expect(inventory.toolchain.amdgpu_status == "unknown", "no driver: unknown");

  const std::string human = inventory.ToHuman();
  Expect(human.find("ROCm Version        : unknown") != std::string::npos,
         "human inventory prints an unknown ROCm version");
  Expect(human.find("unknown CUs") != std::string::npos,
         "human inventory prints an unknown CU count");
  Expect(human.find("unknown threads") != std::string::npos,
         "human inventory prints an unknown core count");

  const auto fingerprint =
      superroc::diagnostics::GenerateMachineFingerprint(inventory);
  Expect(fingerprint.canonical.rocm_version == "unknown",
         "fingerprint reports an unknown ROCm version");
  Expect(fingerprint.canonical.gpu_pci_id == "unknown",
         "fingerprint reports an unknown PCI id");
  Expect(fingerprint.canonical.gpu_architecture == "unknown",
         "fingerprint reports an unknown GPU architecture");
}

// The power profile comes from the firmware interface below the given root. The
// advice names the profile the file holds, also one this code has never seen;
// a machine without the file gets neither a guess nor advice.
void TestPowerProfileIsReadAndNamed() {
  struct Case {
    const char* file;  // nullptr: the machine has no such file
    const char* profile;
    const char* advice;
  };
  for (const Case& c : {
           Case{nullptr, "unknown", ""},
           Case{"\n", "unknown", ""},
           Case{"performance\n", "performance", ""},
           Case{"balanced\n", "balanced",
                "Power profile is balanced. `powerprofilesctl set performance` "
                "can make prompts faster."},
           Case{"custom\n", "custom",
                "Power profile is custom. `powerprofilesctl set performance` "
                "can make prompts faster."},
       }) {
    FakeRoots roots;
    if (c.file != nullptr) {
      WriteFile(roots.sys / "firmware" / "acpi" / "platform_profile", c.file);
    }
    const auto inventory = superroc::diagnostics::CollectSystemInventory(
        superroc::diagnostics::LinuxSysfs(roots.sys, roots.proc, roots.rocm),
        /*probe_hip=*/false);
    const std::string profile = c.profile;
    Expect(inventory.power_profile == profile, "power profile: " + profile);
    Expect(superroc::diagnostics::PowerProfileAdvice(profile) == c.advice,
           "power profile advice: " + profile);
    Expect(inventory.ToJson().find("\"powerProfile\": \"" + profile + "\"") !=
               std::string::npos,
           "JSON inventory names the power profile: " + profile);
    Expect(inventory.ToHuman().find("Power Profile       : " + profile +
                                    "\n") != std::string::npos,
           "human inventory names the power profile: " + profile);
  }
}

void TestComputeUnitsAreNotWorkgroupProcessors() {
  using superroc::diagnostics::ComputeUnitsFromMultiprocessorCount;
  Expect(ComputeUnitsFromMultiprocessorCount("gfx1151", 20) == 40,
         "gfx1151 reports 20 WGPs, which is 40 compute units");
  Expect(ComputeUnitsFromMultiprocessorCount("gfx1100", 48) == 96,
         "RDNA 3 multiprocessors are WGPs");
  Expect(ComputeUnitsFromMultiprocessorCount("gfx1200", 16) == 32,
         "gfx1200 reports workgroup processors");
  Expect(ComputeUnitsFromMultiprocessorCount("gfx1201", 32) == 64,
         "RDNA 4 multiprocessors are WGPs");
  Expect(ComputeUnitsFromMultiprocessorCount("gfx90a", 104) == 104,
         "CDNA reports compute units directly");
  Expect(ComputeUnitsFromMultiprocessorCount("gfx1030", 30) == 30,
         "the mapping is limited to the architectures that report WGPs");
}

void TestEngineRevisionIsTheBuildString() {
  const superroc::diagnostics::DiagnosticReport report;
  Expect(!report.EngineRevision().empty(), "engine revision is never empty");
  Expect(report.EngineRevision() != "0.1.0",
         "engine revision is the build's revision, not a stub");
  Expect(report.ToJson().find("\"engineRevision\": \"0.1.0\"") ==
             std::string::npos,
         "JSON carries no stub engine revision");
}

}  // namespace

int main() {
  std::cout << "Running system inventory diagnostics test suite...\n";

  TestDetectedInventoryReadsTheGivenRoots();
  TestUndetectedFieldsAreUnknown();
  TestPowerProfileIsReadAndNamed();
  TestComputeUnitsAreNotWorkgroupProcessors();
  TestEngineRevisionIsTheBuildString();

  std::cout << "All system inventory diagnostics tests passed.\n";
  return 0;
}
