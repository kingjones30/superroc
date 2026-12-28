// The IOMMU state of a GPU, read from folders like those in /sys.
#include "src/core/hip/gpu_iommu.hpp"

#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace {

int failures = 0;

void Expect(bool ok, const char* what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << "\n";
    ++failures;
  }
}

}  // namespace

int main() {
  namespace fs = std::filesystem;
  using superroc::hip::GpuIommu;
  using superroc::hip::ReadGpuIommu;
  std::string name = (fs::temp_directory_path() / "gpu-iommu-XXXXXX").string();
  if (mkdtemp(name.data()) == nullptr) {
    std::cerr << "FAIL: no temporary folder\n";
    return 1;
  }
  const fs::path root = name;
  Expect(ReadGpuIommu(root / "missing") == GpuIommu::kUnknown,
         "a folder that is not there");
  Expect(ReadGpuIommu(root) == GpuIommu::kUnknown,
         "a folder that is no PCI device");
  std::ofstream(root / "vendor") << "0x1002\n";
  Expect(ReadGpuIommu(root) == GpuIommu::kOff, "a device without a group");
  fs::create_directory(root / "group19");
  fs::create_directory_symlink(root / "group19", root / "iommu_group");
  Expect(ReadGpuIommu(root) == GpuIommu::kOn, "a device in a group");
  Expect(superroc::hip::GpuDeviceDir("0000:c5:00.0") ==
             fs::path("/sys/bus/pci/devices/0000:c5:00.0"),
         "the folder of a bus id");
  fs::remove_all(root);
  std::cout << (failures == 0 ? "PASS" : "FAIL") << "\n";
  return failures == 0 ? 0 : 1;
}
