// Host-only selector. No device code or architecture override required.
#include <hip/hip_runtime_api.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
int main(int argc, char** argv) {
  // A spoofed ISA defeats the safety check on older cards.
  for (char** e = ::environ; *e; ++e) {
    if (std::strncmp(*e, "HSA_OVERRIDE_GFX_VERSION",
                     sizeof("HSA_OVERRIDE_GFX_VERSION") - 1) == 0) {
      std::fprintf(
          stderr,
          "Unset HSA_OVERRIDE_GFX_VERSION and any per-device overrides.\n");
      return 2;
    }
  }
  hipDeviceProp_t p{};
  auto err = hipGetDeviceProperties(&p, 0);
  if (err != hipSuccess) {
    std::fprintf(stderr, "Cannot query HIP device 0: %s\n",
                 hipGetErrorString(err));
    return 2;
  }
  p.gcnArchName[std::strcspn(p.gcnArchName, ":")] = 0;
  if (argc == 2 && std::strcmp(argv[1], "--report") == 0) {
    int runtime = 0;
    if (hipRuntimeGetVersion(&runtime) != hipSuccess) return 2;
    // Deliberately exclude system names, device identifiers and file paths.
    std::printf("target=%s integrated=%d device_memory_MiB=%zu hip_runtime=%d\n",
                p.gcnArchName, p.integrated, p.totalGlobalMem >> 20, runtime);
    return 0;
  }
  std::puts(p.gcnArchName);
}
