// The rules around the NPU, with a mock in its place: the platform is asked
// before the device opens, waits end, and a failure keeps the NPU off for the
// rest of the process. CPU only.
#include "src/npu/npu_runtime.hpp"

#include <iostream>
#include <memory>
#include <string>

#include "tests/npu/npu_mock.hpp"

using superroc::npu::LevelRun;
using superroc::npu::NpuBackend;
using superroc::npu::NpuRun;
using superroc::npu::NpuRuntime;
using superroc::npu::PlatformFacts;
using superroc::npu::RunStatus;
using superroc::npu::test::MockNpuBackend;

namespace {

int g_failures = 0;

void Check(bool cond, const char* name, int line) {
  if (cond)
    return;
  ++g_failures;
  std::cerr << "FAIL " << name << " (line " << line << ")\n";
}
#define CHECK(cond) Check((cond), #cond, __LINE__)

PlatformFacts FixedFirmware() {
  PlatformFacts facts;
  facts.agesa = "StrixHaloPI-FP11 1.0.0.2b";
  facts.bios_vendor = "American Megatrends International, LLC.";
  facts.pmfw = "0x0a640900";
  facts.bios_version = "BIOS 1.12";
  facts.npu_device_present = true;
  return facts;
}

PlatformFacts OldFirmware() {
  PlatformFacts facts = FixedFirmware();
  facts.agesa = "StrixHaloPI-FP11 1.0.0.2";
  return facts;
}

NpuRuntime::Options Options() {
  NpuRuntime::Options options;
  options.timeout_ms = 1234;
  options.xclbin = "/tmp/gemm.xclbin";
  options.insts = "/tmp/gemm-4096x5120.insts";
  return options;
}

// The gate must be consulted BEFORE the device is opened: on a platform that
// hard freezes the host, nothing may touch the NPU.
void TestGateRefusesBeforeOpening() {
  NpuRuntime::ResetProcessQuarantineForTests();
  auto backend = std::make_unique<MockNpuBackend>();
  bool opened = false;
  backend->open_observer = &opened;
  std::string error;
  auto runtime =
      NpuRuntime::Create(std::move(backend), Options(), OldFirmware(), &error);
  CHECK(runtime == nullptr);
  CHECK(!opened);
  CHECK(!error.empty());
  CHECK(error.find("can freeze") != std::string::npos);
}

void TestGateRefusesMissingNpu() {
  NpuRuntime::ResetProcessQuarantineForTests();
  PlatformFacts facts = FixedFirmware();
  facts.npu_device_present = false;
  auto backend = std::make_unique<MockNpuBackend>();
  bool opened = false;
  backend->open_observer = &opened;
  std::string error;
  auto runtime =
      NpuRuntime::Create(std::move(backend), Options(), facts, &error);
  CHECK(runtime == nullptr);
  CHECK(!opened);
}

void TestGateRefusesUnknownPlatform() {
  NpuRuntime::ResetProcessQuarantineForTests();
  PlatformFacts facts = FixedFirmware();
  facts.agesa = "";
  facts.pmfw.clear();
  auto backend = std::make_unique<MockNpuBackend>();
  bool opened = false;
  backend->open_observer = &opened;
  std::string error;
  auto runtime =
      NpuRuntime::Create(std::move(backend), Options(), facts, &error);
  CHECK(runtime == nullptr);
  CHECK(!opened);
}

void TestEmptyAgesaWithFixedPmfwOpens() {
  NpuRuntime::ResetProcessQuarantineForTests();
  PlatformFacts facts = FixedFirmware();
  facts.agesa = "";
  auto backend = std::make_unique<MockNpuBackend>();
  MockNpuBackend* mock = backend.get();
  std::string error;
  auto runtime =
      NpuRuntime::Create(std::move(backend), Options(), facts, &error);
  CHECK(runtime != nullptr);
  CHECK(mock->opened);
}

void TestAllowedPlatformOpens() {
  NpuRuntime::ResetProcessQuarantineForTests();
  auto backend = std::make_unique<MockNpuBackend>();
  MockNpuBackend* mock = backend.get();
  std::string error;
  auto runtime = NpuRuntime::Create(std::move(backend), Options(),
                                    FixedFirmware(), &error);
  CHECK(runtime != nullptr);
  CHECK(mock->opened);
  CHECK(mock->open_xclbin == Options().xclbin);
  CHECK(mock->open_insts == Options().insts);
}

// The bound of a run reaches the backend, and the bound of the wait is the
// same number: no wait may be unbounded.
void TestWaitIsBounded() {
  NpuRuntime::ResetProcessQuarantineForTests();
  auto backend = std::make_unique<MockNpuBackend>();
  MockNpuBackend* mock = backend.get();
  std::string error;
  auto runtime = NpuRuntime::Create(std::move(backend), Options(),
                                    FixedFirmware(), &error);
  CHECK(runtime != nullptr);
  CHECK(mock->run_timeout_ms == Options().timeout_ms);
  CHECK(runtime->Wait(1));
  CHECK(mock->last_wait_timeout_ms == Options().timeout_ms);
  CHECK(mock->last_ticket == 1);
}

// A timeout poisons the NPU: the request falls back to the GPU and the NPU
// stays out for the rest of the process.
void TestTimeoutQuarantinesAndFallsBack() {
  NpuRuntime::ResetProcessQuarantineForTests();
  auto backend = std::make_unique<MockNpuBackend>();
  MockNpuBackend* mock = backend.get();
  mock->wait_status = RunStatus::TimedOut;
  std::string error;
  auto runtime = NpuRuntime::Create(std::move(backend), Options(),
                                    FixedFirmware(), &error);
  CHECK(runtime != nullptr);
  CHECK(!runtime->Wait(1));
  CHECK(!runtime->Healthy());
  CHECK(runtime->Quarantined());
  CHECK(runtime->LastError().find("timed out") != std::string::npos);
  CHECK(NpuRuntime::ProcessQuarantined());

  // The caller falls back to the GPU: no new NPU work is accepted.
  const NpuRun run;
  CHECK(!runtime->Submit(nullptr, &run, 1));
  CHECK(mock->submits == 0);

  // And the NPU stays out for the rest of the process.
  auto second = std::make_unique<MockNpuBackend>();
  bool opened = false;
  second->open_observer = &opened;
  std::string second_error;
  auto refused = NpuRuntime::Create(std::move(second), Options(),
                                    FixedFirmware(), &second_error);
  CHECK(refused == nullptr);
  CHECK(!opened);
  CHECK(second_error.find("failed earlier") != std::string::npos);

  // The quarantine is the process-wide switch, and only the test hook clears
  // it.
  NpuRuntime::ResetProcessQuarantineForTests();
  CHECK(!NpuRuntime::ProcessQuarantined());
}

// Pre-open two runtimes. One times out, the other has work already queued.
void TestPeerQuarantine() {
  NpuRuntime::ResetProcessQuarantineForTests();
  std::string error;
  auto doomed = std::make_unique<MockNpuBackend>();
  doomed->wait_status = RunStatus::TimedOut;
  auto first =
      NpuRuntime::Create(std::move(doomed), Options(), FixedFirmware(), &error);
  auto peer = std::make_unique<MockNpuBackend>();
  auto* mock = peer.get();
  auto second =
      NpuRuntime::Create(std::move(peer), Options(), FixedFirmware(), &error);
  CHECK(first && second);
  if (!first || !second)
    return;
  const NpuRun run{0, 1, 2, 0};
  CHECK(second->Submit(nullptr, &run, 1));
  const auto ticket = second->Ticket();
  CHECK(first->Submit(nullptr, &run, 1));
  CHECK(!first->Wait(first->Ticket()));
  CHECK(second->Quarantined());
  CHECK(!second->Healthy());
  CHECK(!second->LastError().empty());
  CHECK(!second->Submit(nullptr, &run, 1));
  CHECK(mock->submits == 1);
  CHECK(second->NewBuffer(128, &error) < 0);
  CHECK(second->AddProgram("late", &error) < 0);
  CHECK(!second->FinalizeWeights(1));
  CHECK(!second->Wait(ticket));
  CHECK(mock->waits == 1);
  CHECK(mock->last_ticket == ticket);
}

void TestFailedRunQuarantines() {
  NpuRuntime::ResetProcessQuarantineForTests();
  auto backend = std::make_unique<MockNpuBackend>();
  backend->wait_status = RunStatus::Failed;
  std::string error;
  auto runtime = NpuRuntime::Create(std::move(backend), Options(),
                                    FixedFirmware(), &error);
  CHECK(runtime != nullptr);
  CHECK(!runtime->Wait(1));
  CHECK(!runtime->Healthy());
  CHECK(NpuRuntime::ProcessQuarantined());
}

void TestFailedSubmitQuarantines() {
  NpuRuntime::ResetProcessQuarantineForTests();
  auto backend = std::make_unique<MockNpuBackend>();
  backend->submit_succeeds = false;
  std::string error;
  auto runtime = NpuRuntime::Create(std::move(backend), Options(),
                                    FixedFirmware(), &error);
  CHECK(runtime != nullptr);
  const NpuRun run;
  CHECK(!runtime->Submit(nullptr, &run, 1));
  CHECK(!runtime->Healthy());
  CHECK(NpuRuntime::ProcessQuarantined());
}

void TestOpenFailureIsReported() {
  NpuRuntime::ResetProcessQuarantineForTests();
  auto backend = std::make_unique<MockNpuBackend>();
  backend->open_succeeds = false;
  std::string error;
  auto runtime = NpuRuntime::Create(std::move(backend), Options(),
                                    FixedFirmware(), &error);
  CHECK(runtime == nullptr);
  CHECK(!error.empty());
}

void TestSubmissionReachesTheBackend() {
  NpuRuntime::ResetProcessQuarantineForTests();
  auto backend = std::make_unique<MockNpuBackend>();
  MockNpuBackend* mock = backend.get();
  std::string error;
  auto runtime = NpuRuntime::Create(std::move(backend), Options(),
                                    FixedFirmware(), &error);
  CHECK(runtime != nullptr);
  const NpuRun runs[2] = {{1, 3, 5, 0}, {5, 4, 6, 2}};
  CHECK(runtime->Submit(nullptr, runs, 2));
  CHECK(mock->submits == 1);
  CHECK(mock->last_runs.size() == 2);
  CHECK(mock->last_runs[1].input == 5 && mock->last_runs[1].program == 2);
  LevelRun shape;
  shape.rows = 512;
  CHECK(runtime->AddProgram(shape, &error) >= 0);
  CHECK(mock->level_runs.size() == 1 && mock->level_runs[0] == shape);
  CHECK(runtime->Ticket() == 1);
}

// Memory goes back while the NPU works, and stays where a late run may still
// write once it has failed.
void TestBuffersAreGivenBack() {
  NpuRuntime::ResetProcessQuarantineForTests();
  auto backend = std::make_unique<MockNpuBackend>();
  MockNpuBackend* mock = backend.get();
  std::string error;
  auto runtime = NpuRuntime::Create(std::move(backend), Options(),
                                    FixedFirmware(), &error);
  CHECK(runtime != nullptr);
  const int first = runtime->NewBuffer(64, &error);
  const int second = runtime->NewBuffer(64, &error);
  runtime->FreeBuffer(first);
  CHECK(mock->freed == std::vector<int>{first});
  mock->wait_status = RunStatus::TimedOut;
  CHECK(!runtime->Wait(0));
  runtime->FreeBuffer(second);
  CHECK(mock->freed.size() == 1);
}

}  // namespace

int main() {
  TestGateRefusesBeforeOpening();
  TestGateRefusesMissingNpu();
  TestGateRefusesUnknownPlatform();
  TestEmptyAgesaWithFixedPmfwOpens();
  TestAllowedPlatformOpens();
  TestWaitIsBounded();
  TestTimeoutQuarantinesAndFallsBack();
  TestPeerQuarantine();
  TestFailedRunQuarantines();
  TestFailedSubmitQuarantines();
  TestOpenFailureIsReported();
  TestSubmissionReachesTheBackend();
  TestBuffersAreGivenBack();
  if (g_failures != 0) {
    std::cerr << g_failures << " checks failed\n";
    return 1;
  }
  std::cout << "all checks passed\n";
  return 0;
}
