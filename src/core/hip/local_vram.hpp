#pragma once
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime_api.h>

#include "src/core/amd/target.hpp"

namespace superroc::hip {
// Device topology, not the ISA number, determines weight placement.
// On an unknown device prefer an allocation failure to silent PCIe paging.
inline bool RequiresLocalVram() {
  if constexpr (!amd::kPreview)
    return false;
  int device = -1;
  if (hipGetDevice(&device) != hipSuccess)
    return true;
  thread_local int last = -1;
  thread_local int integrated = 0;
  if (device != last) {
    if (hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated,
                              device) != hipSuccess)
      return true;
    last = device;
  }
  return !integrated;
}
}  // namespace superroc::hip
#endif
