// A library that is not a plugin of this version of the engine: it has the
// factory, but not the function that says which version of the interface it
// was built with. Its factory would hand out a backend, so a loader that does
// not read the version first would take it, and the test wants it refused.
#include "tests/npu/npu_mock.hpp"

extern "C" __attribute__((visibility("default"))) superroc::npu::NpuBackend*
superroc_npu_create_backend(int) {
  return new superroc::npu::test::MockNpuBackend();
}
