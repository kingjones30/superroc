#ifndef SUPERROC_CORE_DIAGNOSTICS_FINGERPRINT_H_
#define SUPERROC_CORE_DIAGNOSTICS_FINGERPRINT_H_

#include <cstdint>
#include <string>
#include <string_view>

#include "src/core/diagnostics/system_inventory.h"

namespace superroc::diagnostics {

struct CanonicalFingerprint {
  std::string schema_version{"1.0.0"};
  std::string cpu_model{"unknown"};
  std::string cpu_architecture{"unknown"};
  std::uint32_t cpu_logical_cores{0};
  std::uint32_t cpu_physical_cores{0};
  std::uint64_t memory_total_bytes{0};
  std::string memory_type{"unknown"};
  std::string gpu_name{"unknown"};
  std::string gpu_architecture{"unknown"};
  std::uint32_t gpu_compute_units{0};
  std::string gpu_driver{"unknown"};
  std::string gpu_pci_id{"unknown"};
  std::string kernel_release{"unknown"};
  std::string rocm_version{"unknown"};
  std::string cxx_compiler{"unknown"};
  std::string cpp_standard{"unknown"};

  [[nodiscard]] std::string CanonicalJson() const;
  [[nodiscard]] std::string ComputeFingerprintId() const;
};

struct MachineFingerprint {
  std::string fingerprint_id;
  CanonicalFingerprint canonical;

  [[nodiscard]] std::string ToJson() const;
  [[nodiscard]] std::string ToHuman() const;
};

[[nodiscard]] MachineFingerprint GenerateMachineFingerprint(
    const SystemInventory& inventory);

[[nodiscard]] std::string ComputeSha256Hex(std::string_view data);

}  // namespace superroc::diagnostics

#endif  // SUPERROC_CORE_DIAGNOSTICS_FINGERPRINT_H_
