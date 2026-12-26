#include "src/core/diagnostics/system_inventory.h"

#include <iomanip>
#include <sstream>

#include "src/core/amd/target.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
#endif

namespace superroc::diagnostics {

namespace {

std::string EscapeJsonStr(std::string_view str) {
  std::ostringstream oss;
  for (const char ch : str) {
    if (ch == '"') {
      oss << "\\\"";
    } else if (ch == '\\') {
      oss << "\\\\";
    } else if (ch == '\n') {
      oss << "\\n";
    } else if (ch == '\t') {
      oss << "\\t";
    } else {
      oss << ch;
    }
  }
  return oss.str();
}

// The compiler that built this translation unit, from the predefined macros.
std::string CompilerVersionString() {
#if defined(__clang__)
  return "Clang " __clang_version__;
#elif defined(__GNUC__)
  return "GCC " __VERSION__;
#else
  return "unknown";
#endif
}

// The C++ standard this translation unit was compiled as (C++17 -> "C++17").
std::string CppStandardString() {
#if defined(_MSVC_LANG)
  constexpr long kValue = _MSVC_LANG;
#else
  constexpr long kValue = __cplusplus;
#endif
  if (kValue < 201103L) {
    return "unknown";
  }
  return "C++" + std::to_string(kValue / 100 - 2000);
}

}  // namespace

std::uint32_t ComputeUnitsFromMultiprocessorCount(
    std::string_view architecture, std::uint32_t multiprocessor_count) {
  const bool wgp_mode = architecture.starts_with("gfx11") ||
                        architecture == "gfx1201" || architecture == "gfx1200";
  return wgp_mode ? multiprocessor_count * 2U : multiprocessor_count;
}

SystemInventory CollectSystemInventory(const LinuxSysfs& sysfs,
                                       bool probe_hip) {
  SystemInventory inv;

  // 1. CPU topology
  if (const auto cpu_opt = sysfs.QueryCpuInfo()) {
    inv.cpu.model_name = cpu_opt->model_name;
    inv.cpu.vendor = cpu_opt->vendor_id;
    inv.cpu.logical_cores = cpu_opt->logical_cores;
    inv.cpu.physical_cores = cpu_opt->physical_cores;
    inv.cpu.numa_nodes = cpu_opt->numa_nodes;
    inv.cpu.source = "/proc/cpuinfo";
  }

  // 2. Memory
  if (const auto mem_opt = sysfs.QueryMemInfo()) {
    inv.memory.total_bytes = mem_opt->total_bytes;
    inv.memory.available_bytes = mem_opt->available_bytes;
    inv.memory.free_bytes = mem_opt->free_bytes;
    inv.memory.is_unified = mem_opt->is_unified_memory;
    inv.memory.source = "/proc/meminfo";
  }

  // 3. Kernel release and CPU architecture
  if (const auto uname_opt = sysfs.QueryUname()) {
    if (!uname_opt->release.empty()) {
      inv.toolchain.kernel_release = uname_opt->release;
    }
    if (!uname_opt->machine.empty()) {
      inv.cpu.architecture = uname_opt->machine;
    }
    inv.toolchain.source = "uname(2)";
  }

  // 4. ROCm version, from the file the installed toolkit writes
  if (const auto rocm = sysfs.QueryRocmVersion()) {
    inv.toolchain.rocm_version = *rocm;
    inv.toolchain.source =
        inv.toolchain.source == "unknown"
            ? std::string("/opt/rocm/.info/version")
            : inv.toolchain.source + " + /opt/rocm/.info/version";
  }

  inv.power_profile = sysfs.QueryPowerProfile();

  inv.toolchain.cxx_compiler = CompilerVersionString();
  inv.toolchain.cpp_standard = CppStandardString();

  // 5. GPU from sysfs
  const auto gpus = sysfs.QueryDrmGpuDevices();
  if (!gpus.empty()) {
    const auto& primary_gpu = gpus[0];
    if (!primary_gpu.driver.empty()) {
      inv.gpu.driver_name = primary_gpu.driver;
    }
    if (!primary_gpu.pci_id.empty()) {
      inv.gpu.pci_id = primary_gpu.pci_id;
    }
    if (!primary_gpu.pci_slot.empty()) {
      inv.gpu.pci_slot = primary_gpu.pci_slot;
    }
    if (!primary_gpu.power_mode.empty()) {
      inv.gpu.power_mode = primary_gpu.power_mode;
    }
    inv.gpu.temperatures = primary_gpu.hwmon_sensors;
    inv.gpu.source = "/sys/class/drm";
    inv.toolchain.amdgpu_status =
        primary_gpu.driver == "amdgpu" ? "loaded" : "unknown";

    const std::string_view pci_view = primary_gpu.pci_id;
    if (pci_view.find("1002:1586") != std::string_view::npos ||
        pci_view.find("1002:1587") != std::string_view::npos ||
        pci_view.find("1002:1588") != std::string_view::npos) {
      inv.gpu.architecture = "gfx1151";
      inv.gpu.availability = "available";
    } else if (!pci_view.empty()) {
      inv.gpu.architecture = primary_gpu.pci_id;
      inv.gpu.availability = "unsupported GPU (" + primary_gpu.pci_id + ")";
    }
  }

  // 6. GPU device query
  if (probe_hip) {
#if defined(ENGINE_ENABLE_HIP)
    int dev_count = 0;
    const hipError_t err = hipGetDeviceCount(&dev_count);
    if (err == hipSuccess && dev_count > 0) {
      hipDeviceProp_t prop{};
      if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
        inv.gpu.name = prop.name;
        inv.gpu.raw_arch_name = prop.gcnArchName;
        inv.gpu.total_memory_bytes = prop.totalGlobalMem;
        inv.gpu.compute_units = ComputeUnitsFromMultiprocessorCount(
            prop.gcnArchName,
            static_cast<std::uint32_t>(prop.multiProcessorCount));

        // HIP appends optional feature flags after a colon.
        const std::string_view raw_view(prop.gcnArchName);
        inv.gpu.architecture = amd::Base(raw_view);
        if (amd::Matches(raw_view)) {
          inv.gpu.availability = amd::kPreview ? "experimental" : "available";
        } else {
          inv.gpu.availability = "unsupported architecture";
        }
        inv.gpu.source = inv.gpu.source == "unknown"
                             ? std::string("HIP")
                             : "HIP + " + inv.gpu.source;
      }
    } else {
      inv.gpu.availability =
          "unavailable (" + std::string(hipGetErrorName(err)) + ")";
    }
#else
    inv.gpu.availability = "uncompiled (ENGINE_ENABLE_HIP=OFF)";
#endif
  }

  return inv;
}

std::string SystemInventory::ToJson() const {
  std::ostringstream oss;
  oss << "{\n";
  oss << "  \"powerProfile\": \"" << EscapeJsonStr(power_profile) << "\",\n";

  // CPU
  oss << "  \"cpu\": {\n";
  oss << "    \"modelName\": \"" << EscapeJsonStr(cpu.model_name) << "\",\n";
  oss << "    \"vendor\": \"" << EscapeJsonStr(cpu.vendor) << "\",\n";
  oss << "    \"architecture\": \"" << EscapeJsonStr(cpu.architecture)
      << "\",\n";
  oss << "    \"logicalCores\": " << cpu.logical_cores << ",\n";
  oss << "    \"physicalCores\": " << cpu.physical_cores << ",\n";
  oss << "    \"numaNodes\": " << cpu.numa_nodes << ",\n";
  oss << "    \"source\": \"" << EscapeJsonStr(cpu.source) << "\"\n";
  oss << "  },\n";

  // Memory
  oss << "  \"memory\": {\n";
  oss << "    \"totalBytes\": " << memory.total_bytes << ",\n";
  oss << "    \"availableBytes\": " << memory.available_bytes << ",\n";
  oss << "    \"freeBytes\": " << memory.free_bytes << ",\n";
  oss << "    \"memoryType\": \"" << EscapeJsonStr(memory.memory_type)
      << "\",\n";
  oss << "    \"isUnified\": " << (memory.is_unified ? "true" : "false")
      << ",\n";
  oss << "    \"source\": \"" << EscapeJsonStr(memory.source) << "\"\n";
  oss << "  },\n";

  // GPU
  oss << "  \"gpu\": {\n";
  oss << "    \"name\": \"" << EscapeJsonStr(gpu.name) << "\",\n";
  oss << "    \"architecture\": \"" << EscapeJsonStr(gpu.architecture)
      << "\",\n";
  oss << "    \"rawArchName\": \"" << EscapeJsonStr(gpu.raw_arch_name)
      << "\",\n";
  oss << "    \"computeUnits\": " << gpu.compute_units << ",\n";
  oss << "    \"totalMemoryBytes\": " << gpu.total_memory_bytes << ",\n";
  oss << "    \"driverName\": \"" << EscapeJsonStr(gpu.driver_name) << "\",\n";
  oss << "    \"pciId\": \"" << EscapeJsonStr(gpu.pci_id) << "\",\n";
  oss << "    \"pciSlot\": \"" << EscapeJsonStr(gpu.pci_slot) << "\",\n";
  oss << "    \"powerMode\": \"" << EscapeJsonStr(gpu.power_mode) << "\",\n";
  oss << "    \"clockState\": \"" << EscapeJsonStr(gpu.clock_state) << "\",\n";
  oss << "    \"availability\": \"" << EscapeJsonStr(gpu.availability)
      << "\",\n";
  oss << "    \"temperatures\": {";
  if (!gpu.temperatures.empty()) {
    oss << "\n";
    std::size_t idx = 0;
    for (const auto& [k, v] : gpu.temperatures) {
      oss << "      \"" << EscapeJsonStr(k) << "\": \"" << EscapeJsonStr(v)
          << "\"";
      if (++idx < gpu.temperatures.size()) {
        oss << ",";
      }
      oss << "\n";
    }
    oss << "    },\n";
  } else {
    oss << "},\n";
  }
  oss << "    \"source\": \"" << EscapeJsonStr(gpu.source) << "\"\n";
  oss << "  },\n";

  // Toolchain & Drivers
  oss << "  \"toolchain\": {\n";
  oss << "    \"kernelRelease\": \"" << EscapeJsonStr(toolchain.kernel_release)
      << "\",\n";
  oss << "    \"amdgpuStatus\": \"" << EscapeJsonStr(toolchain.amdgpu_status)
      << "\",\n";
  oss << "    \"rocmVersion\": \"" << EscapeJsonStr(toolchain.rocm_version)
      << "\",\n";
  oss << "    \"cxxCompiler\": \"" << EscapeJsonStr(toolchain.cxx_compiler)
      << "\",\n";
  oss << "    \"cppStandard\": \"" << EscapeJsonStr(toolchain.cpp_standard)
      << "\",\n";
  oss << "    \"source\": \"" << EscapeJsonStr(toolchain.source) << "\"\n";
  oss << "  }\n";

  oss << "}\n";
  return oss.str();
}

std::string SystemInventory::ToHuman() const {
  std::ostringstream oss;
  oss << "=== Hardware and Software Inventory ===\n\n";

  const auto count_or_unknown = [](std::uint64_t value) -> std::string {
    return value == 0 ? std::string("unknown") : std::to_string(value);
  };

  oss << "CPU Model           : " << cpu.model_name << " ("
      << count_or_unknown(cpu.logical_cores) << " threads, " << cpu.architecture
      << ")\n";
  oss << "System Memory       : ";
  if (memory.total_bytes == 0) {
    oss << "unknown";
  } else {
    oss << (memory.total_bytes / (1024ULL * 1024 * 1024)) << " GiB";
  }
  oss << " (" << memory.memory_type << ")\n";
  oss << "GPU Model           : " << gpu.name << " [" << gpu.architecture
      << ", " << count_or_unknown(gpu.compute_units) << " CUs] ("
      << gpu.availability << ")\n";
  oss << "Power Profile       : " << power_profile << "\n";
  oss << "Linux Kernel        : " << toolchain.kernel_release << "\n";
  oss << "ROCm Version        : " << toolchain.rocm_version << "\n";

  return oss.str();
}

}  // namespace superroc::diagnostics
