// Linked into every program that is not the engine itself: applies the
// engine's defaults for the GPU runtime before main, so a test or a tool
// copies the way the engine does (gpu_runtime_environment.hpp), and lets a
// signal end it behind the running pass (stop_behind_pass.hpp).
#include "src/core/amd/target.hpp"
#include "src/core/gpu_runtime_environment.hpp"
#include "src/core/stop_behind_pass.hpp"

// Null in a program that does not use the GPU runtime.
extern "C" [[gnu::weak]] int hipDeviceSynchronize();

namespace {

[[gnu::constructor]] void ApplyBeforeMain() {
  if constexpr (superroc::amd::kIntegrated)
    superroc::core::ApplyGpuRuntimeDefaults();
  if (hipDeviceSynchronize != nullptr)
    superroc::core::StopBehindRunningPass([] { (void)hipDeviceSynchronize(); });
}

}  // namespace
