// The NPU plugin loader (LoadNpuPlugin): the search order and the factory.
// No device is opened here -- creating the backend object does not touch
// the NPU (its constructor only initialises members), so the whole test is
// CPU work.
#include <cstdlib>
#include <iostream>
#include <string>

#include "src/npu/npu_gemm.hpp"

namespace {

int failures_count = 0;

#define CHECK(cond)                                                     \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::cerr << "FAIL " << __func__ << ":" << __LINE__ << ": " #cond \
                << std::endl;                                           \
      ++failures_count;                                                 \
    }                                                                   \
  } while (false)

void SetPlugin(const char* path) {
  setenv("SUPERROC_NPU_PLUGIN", path, 1);
}

}  // namespace

int main() {
  // (1) A plugin path that does not exist: the loader refuses and says the
  // library was not found.
  const char* built = std::getenv("SUPERROC_NPU_PLUGIN");
  const std::string path =
      built != nullptr ? built : "libsuperroc_npu_model.so";
  SetPlugin("/nonexistent/libsuperroc_npu.so");
  {
    std::string error;
    auto backend = ::superroc::npu::LoadNpuPlugin(&error);
    CHECK(backend == nullptr);
    CHECK(error.find("was not found") != std::string::npos);
    std::cout << (backend == nullptr &&
                          error.find("was not found") != std::string::npos
                      ? "ok "
                      : "FAIL ")
              << "a missing plugin refuses with the not-found error"
              << std::endl;
  }

  // (2) The built plugin: the factory returns a backend. Creating it opens
  // no device (that happens in Open, which this test never calls).
  SetPlugin(path.c_str());
  {
    std::string error;
    auto backend = ::superroc::npu::LoadNpuPlugin(&error);
    if (backend == nullptr) {
      std::cout << "FAIL the built plugin did not load: " << error << std::endl;
      ++failures_count;
    } else {
      std::cout << "ok the built plugin loads a backend" << std::endl;
    }
  }

  // (3) A library without the function that says which version of the
  // interface it was built with: refused with the version as the reason, and
  // its factory is not called -- if it were, this library's factory would
  // hand out a backend and the load would succeed.
  const char* stale_env = std::getenv("SUPERROC_NPU_PLUGIN_NOABI");
  const std::string stale =
      stale_env != nullptr ? stale_env : "libsuperroc_npu_plugin_no_abi.so";
  SetPlugin(stale.c_str());
  {
    std::string error;
    auto backend = ::superroc::npu::LoadNpuPlugin(&error);
    CHECK(backend == nullptr);
    CHECK(error.find("was built for another version of the engine") !=
          std::string::npos);
    std::cout << (backend == nullptr &&
                          error.find("was built for another version of the "
                                     "engine") != std::string::npos
                      ? "ok "
                      : "FAIL ")
              << "a plugin without the version is refused: " << error
              << std::endl;
  }

  if (failures_count != 0) {
    std::cout << "FAILURES: " << failures_count << std::endl;
    return 1;
  }
  std::cout << "all checks passed" << std::endl;
  return 0;
}
