// What the engine needs from the NPU: buffers that the GPU and the NPU share,
// and runs in the order of a GPU queue. xrt_backend.cpp implements it for the
// device, the tests' libraries stand in for it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "src/npu/level_stream.hpp"

namespace superroc::npu {

// The library exports `superroc_npu_plugin_abi()`, which answers this number,
// and `superroc_npu_create_backend(int abi)`, which answers null when `abi` is
// not the version of this interface that it was built with. The loader reads
// the number before it calls the factory: a library that does not have the
// function, or that was built for another version of the interface, is
// refused without its factory being called.
inline constexpr int kNpuPluginAbi = 3;

enum class RunStatus {
  Completed,
  TimedOut,
  Failed,
};

// One run: which buffers it reads and writes, and its program.
struct NpuRun {
  int input = 0;
  int weights = 0;
  int result = 0;
  int program = 0;
};

// After a run that failed or timed out, the backend is not used again.
class NpuBackend {
public:
  virtual ~NpuBackend() = default;

  // False only for a stand-in that computes or waits in place of the NPU (the
  // tests' libraries). Everything else needs the platform's permission first.
  virtual bool OpensDevice() const { return true; }

  // The longest time one run may take. Called before Open.
  virtual void SetRunTimeout(std::uint32_t timeout_ms) = 0;

  // Opens the NPU with the program image `xclbin`; `insts` is the instruction
  // stream of program 0, or empty when AddProgram makes them all.
  virtual bool Open(const std::string& xclbin, const std::string& insts,
                    std::string* error) = 0;

  // Loads the instruction stream for another row count or input width.
  // Returns its program number, -1 on failure.
  virtual int AddProgram(const std::string& insts, std::string* error) = 0;

  // The same for a run with 4-bit weights, whose stream is made here.
  virtual int AddProgram(const LevelRun& run, std::string* error) = 0;

  // A buffer that the GPU writes and the NPU maps. Returns its number, -1 on
  // failure. Host and Device are the CPU's and the GPU's address of it.
  virtual int NewBuffer(std::size_t bytes, std::string* error) = 0;
  virtual void* Host(int id) const = 0;
  virtual void* Device(int id) const = 0;

  // Gives back the memory of a buffer that no run and no GPU work uses any
  // more. Its number is not used again.
  virtual void FreeBuffer(int id) = 0;

  // Hands a buffer that the CPU wrote to the NPU.
  virtual bool FinalizeWeights(int id) = 0;

  // Puts `count` runs into the GPU queue `stream`. They start when the work
  // queued before them is done, one after the other, and the queue does not
  // wait for them. A run may read what an earlier one of them writes; such a
  // result is for the NPU alone.
  virtual bool Submit(void* stream, const NpuRun* runs, int count) = 0;

  // Blocks until submission `ticket` is done, at most `timeout_ms`.
  virtual RunStatus Wait(std::uint64_t ticket, std::uint32_t timeout_ms) = 0;

  // Makes the GPU queue `stream` wait for submission `ticket` without the host.
  // The queue goes on after a failure too, so ask Wait for the outcome before
  // anything that was computed is used. False = not possible here, nothing was
  // queued.
  virtual bool QueueWait(void* /*stream*/, std::uint64_t /*ticket*/) {
    return false;
  }

  // The number of submissions so far, which is the ticket of the last one.
  virtual std::uint64_t Ticket() const = 0;

  // How long runs have been going on since Open, in seconds.
  virtual double BusySeconds() const = 0;
};

}  // namespace superroc::npu
