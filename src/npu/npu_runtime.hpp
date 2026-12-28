// The rules around the NPU: the platform is asked before the device is opened,
// no wait is endless, and after one failure the NPU stays off for the rest of
// the process.
#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

#include "src/npu/npu_backend.hpp"
#include "src/npu/platform_gate.hpp"
#include "src/npu/serve_status.hpp"

namespace superroc::npu {

class NpuRuntime {
public:
  struct Options {
    // Bound on one run and on a wait for it.
    std::uint32_t timeout_ms{8000};
    std::string xclbin;
    std::string insts;
  };

  // Null, with the reason in `error`, when the platform does not allow the NPU
  // and the GPU to work together, after an earlier failure in this process, or
  // when the device does not open. No setting gets round the platform check.
  static std::unique_ptr<NpuRuntime> Create(std::unique_ptr<NpuBackend> backend,
                                            const Options& options,
                                            const PlatformFacts& facts,
                                            std::string* error);

  ~NpuRuntime();

  NpuRuntime(const NpuRuntime&) = delete;
  NpuRuntime& operator=(const NpuRuntime&) = delete;

  // See NpuBackend. All of them refuse once a run has failed.
  int NewBuffer(std::size_t bytes, std::string* error);
  void* Host(int id) const;
  void* Device(int id) const;
  bool FinalizeWeights(int id);
  void FreeBuffer(int id);
  int AddProgram(const std::string& insts, std::string* error);
  int AddProgram(const LevelRun& run, std::string* error);
  bool Submit(void* stream, const NpuRun* runs, int count);
  std::uint64_t Ticket() const noexcept;

  // Blocks until `ticket` is done, at most Options::timeout_ms. False = it
  // failed or took longer: its results must not be used.
  bool Wait(std::uint64_t ticket);

  // The GPU queue `stream` waits by itself; no host call, and no measured wait.
  // Call Wait for the outcome once the queue is empty. False = not possible.
  bool QueueWait(void* stream, std::uint64_t ticket);

  // Since Create: how long runs have been going on, and how long waits held a
  // GPU queue.
  double BusySeconds() const;
  double WaitedSeconds() const noexcept { return waited_; }

  bool Healthy() const noexcept;
  // True when this runtime, or an earlier one in this process, has failed.
  bool Quarantined() const noexcept;
  // Why. Read it after the queue that held the waits is empty.
  const std::string& LastError() const noexcept;

  static bool ProcessQuarantined() noexcept;
  static void ResetProcessQuarantineForTests() noexcept;

private:
  RuntimeObservation observation_;
  NpuRuntime();
  void Quarantine(const std::string& reason);
  bool Refused(std::string* error) const;

  std::unique_ptr<NpuBackend> backend_;
  Options options_;
  // Written where the queue waits, read where the next work is queued.
  std::atomic<bool> healthy_{true};
  std::atomic<double> waited_{0.0};
  std::string last_error_;
};

}  // namespace superroc::npu
