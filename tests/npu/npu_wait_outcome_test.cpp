// A run that times out or fails turns the NPU off, through the wait that stands
// in the GPU's queue. GPU, no NPU.
#include <hip/hip_runtime.h>

#include <iostream>
#include <memory>
#include <string>

#include "src/npu/npu_gemm.hpp"
#include "src/npu/npu_runtime.hpp"
#include "tests/npu/npu_mock.hpp"

using superroc::npu::NpuGemm;
using superroc::npu::NpuRuntime;
using superroc::npu::RunStatus;
using superroc::npu::test::MockNpuBackend;

namespace {

int failures = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      ++failures;                                                      \
      std::cerr << "FAIL " << #cond << " (line " << __LINE__ << ")\n"; \
    }                                                                  \
  } while (0)

void TestWait(RunStatus status) {
  NpuRuntime::ResetProcessQuarantineForTests();
  auto backend = std::make_unique<MockNpuBackend>();
  backend->wait_status = status;
  MockNpuBackend* mock = backend.get();
  std::string error;
  superroc::npu::PlatformFacts facts;
  facts.pmfw = "0x0a640900";
  facts.npu_device_present = true;
  auto gemm = NpuGemm::CreateForTests(
      NpuRuntime::Create(std::move(backend), {1234, "x", "y"}, facts, &error),
      {});
  CHECK(gemm != nullptr);
  hipStream_t stream = nullptr;
  CHECK(hipStreamCreate(&stream) == hipSuccess);
  if (gemm == nullptr || stream == nullptr)
    return;
  CHECK(gemm->Wait(stream, 1));
  CHECK(hipStreamSynchronize(stream) == hipSuccess);
  const bool good = status == RunStatus::Completed;
  CHECK(mock->waits == 1);
  CHECK(mock->last_ticket == 1);
  CHECK(gemm->Healthy() == good);
  CHECK(gemm->LastError().empty() == good);
  CHECK(NpuRuntime::ProcessQuarantined() == !good);
  const int id = 0;
  CHECK(gemm->Submit(stream, 0, &id, &id, 1) == good);
  (void)hipStreamDestroy(stream);
  NpuRuntime::ResetProcessQuarantineForTests();
}

}  // namespace

int main() {
  TestWait(RunStatus::Completed);
  TestWait(RunStatus::TimedOut);
  TestWait(RunStatus::Failed);
  if (failures != 0) {
    std::cerr << failures << " checks failed\n";
    return 1;
  }
  std::cout << "all checks passed\n";
  return 0;
}
