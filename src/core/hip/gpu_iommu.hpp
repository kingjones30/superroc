#ifndef SUPERROC_CORE_HIP_GPU_IOMMU_HPP_
#define SUPERROC_CORE_HIP_GPU_IOMMU_HPP_

#include <filesystem>
#include <string>
#include <system_error>

namespace superroc::hip {

/// Whether the system's IOMMU stands between the GPU and the memory. With it,
/// also when it passes addresses through unchanged, every page the GPU touches
/// costs more: a kernel whose groups read weights in many places at once loses
/// there and wins without it.
enum class GpuIommu { kUnknown, kOff, kOn };

/// `device_dir` is the GPU's folder in /sys/bus/pci/devices.
[[nodiscard]] inline GpuIommu ReadGpuIommu(
    const std::filesystem::path& device_dir) {
  std::error_code error;
  if (!std::filesystem::is_directory(device_dir, error) ||
      !std::filesystem::exists(device_dir / "vendor", error)) {
    return GpuIommu::kUnknown;
  }
  return std::filesystem::exists(device_dir / "iommu_group", error)
             ? GpuIommu::kOn
             : GpuIommu::kOff;
}

/// The folder for a bus id as hipDeviceGetPCIBusId writes it ("0000:c5:00.0").
[[nodiscard]] inline std::filesystem::path GpuDeviceDir(
    const std::string& bus_id) {
  return std::filesystem::path("/sys/bus/pci/devices") / bus_id;
}

}  // namespace superroc::hip

#endif  // SUPERROC_CORE_HIP_GPU_IOMMU_HPP_
