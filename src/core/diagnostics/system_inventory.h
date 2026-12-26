#ifndef SUPERROC_CORE_DIAGNOSTICS_SYSTEM_INVENTORY_H_
#define SUPERROC_CORE_DIAGNOSTICS_SYSTEM_INVENTORY_H_

#include <cstdint>
#include <map>
#include <string>
#include <string_view>

#include "src/core/diagnostics/linux_sysfs.h"

namespace superroc::diagnostics {

struct CpuInventory {
  std::string model_name{"unknown"};
  std::string vendor{"unknown"};
  std::string architecture{"unknown"};
  std::uint32_t logical_cores{0};
  std::uint32_t physical_cores{0};
  std::uint32_t numa_nodes{0};
  std::string source{"unknown"};
};

struct MemoryInventory {
  std::uint64_t total_bytes{0};
  std::uint64_t available_bytes{0};
  std::uint64_t free_bytes{0};
  std::string memory_type{"unknown"};
  bool is_unified{false};
  std::string source{"unknown"};
};

struct GpuInventory {
  std::string name{"unknown"};
  std::string architecture{"unknown"};
  std::string raw_arch_name{"unknown"};
  std::uint32_t compute_units{0};
  std::uint64_t total_memory_bytes{0};
  std::string driver_name{"unknown"};
  std::string pci_id{"unknown"};
  std::string pci_slot{"unknown"};
  std::string power_mode{"unknown"};
  std::string clock_state{"unknown"};
  std::map<std::string, std::string> temperatures;
  std::string availability{"unknown"};
  std::string source{"unknown"};
};

struct DriverToolchainInventory {
  std::string kernel_release{"unknown"};
  std::string amdgpu_status{"unknown"};
  std::string rocm_version{"unknown"};
  std::string cxx_compiler{"unknown"};
  std::string cpp_standard{"unknown"};
  std::string source{"unknown"};
};

struct SystemInventory {
  CpuInventory cpu;
  MemoryInventory memory;
  GpuInventory gpu;
  DriverToolchainInventory toolchain;
  // LinuxSysfs::QueryPowerProfile.
  std::string power_profile{"unknown"};

  [[nodiscard]] std::string ToJson() const;
  [[nodiscard]] std::string ToHuman() const;
};

// probe_hip = false skips the GPU device query, so an inventory can be read
// from a caller-supplied sysfs root without touching the host GPU.
[[nodiscard]] SystemInventory CollectSystemInventory(
    const LinuxSysfs& sysfs = LinuxSysfs(), bool probe_hip = true);

// HIP reports one multiprocessor per workgroup processor on RDNA 3/3.5/4
// (gfx11xx, gfx1201), and each workgroup processor holds two compute units,
// so the reported count there is half the CU count. Earlier generations and
// CDNA report compute units directly.
[[nodiscard]] std::uint32_t ComputeUnitsFromMultiprocessorCount(
    std::string_view architecture, std::uint32_t multiprocessor_count);

}  // namespace superroc::diagnostics

#endif  // SUPERROC_CORE_DIAGNOSTICS_SYSTEM_INVENTORY_H_
