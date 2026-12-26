// Linked into every program that is not the engine itself: applies the
// engine's defaults for the GPU runtime before main, so a test or a tool
// copies the way the engine does. See gpu_runtime_environment.hpp.
#include "src/core/amd/target.hpp"
#include "src/core/gpu_runtime_environment.hpp"

namespace {

[[gnu::constructor]] void ApplyBeforeMain() {
  if (!superroc::amd::kPreview)
    superroc::core::ApplyGpuRuntimeDefaults();
}

}  // namespace
