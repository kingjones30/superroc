// Matrix products on the NPU in the order of a GPU queue: 1024 output columns
// at a time with 8-bit weights, or whole matrices with our 4-bit ones
// (level_stream.hpp).
//
// The engine links no NPU library. Create loads one (LoadNpuPlugin) after the
// platform check, together with the program files of a directory that the user
// names (docs/NPU.md).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

#include "src/npu/npu_backend.hpp"
#include "src/npu/platform_gate.hpp"

namespace superroc::npu {

class NpuRuntime;

// Loads the NPU library: the path in SUPERROC_NPU_PLUGIN, or else
// libsuperroc_npu.so beside the program. It is never unloaded. Null, with the
// reason in `error`, when there is none, when it is not a library of this
// engine, or when it was built for another version of the interface.
std::unique_ptr<NpuBackend> LoadNpuPlugin(std::string* error);

class NpuGemm {
public:
  struct Config {
    std::string xclbin;
    // Instruction stream of program 0, made for m rows of k values. Empty for
    // an image that takes 4-bit weights: LevelProgram makes its programs.
    std::string insts;
    // Rows that a buffer holds, the most that a run can compute.
    std::uint32_t tokens{4096};
    std::uint32_t m{4096};
    std::uint32_t k{5120};
    std::uint32_t n{1024};
  };

  // Null, with the reason in `error`, when the platform, the library, or the
  // device refuses.
  static std::unique_ptr<NpuGemm> Create(const Config& config,
                                         const PlatformFacts& facts,
                                         std::string* error);
  static std::unique_ptr<NpuGemm> CreateForTests(
      std::unique_ptr<NpuRuntime> runtime, const Config& config);

  ~NpuGemm();

  NpuGemm(const NpuGemm&) = delete;
  NpuGemm& operator=(const NpuGemm&) = delete;

  // Bytes of the input rows (tokens x k), of one weight slice (k x n) and of
  // its result (tokens x n). Nine bytes hold eight values.
  std::size_t ABytes() const noexcept;
  std::size_t BBytes() const noexcept;
  std::size_t CBytes() const noexcept;

  // See NpuBackend.
  int NewBuffer(std::size_t bytes, std::string* error);
  void* Host(int id) const;
  void* Device(int id) const;
  bool FinalizeWeights(int id);
  void FreeBuffer(int id);

  // The program for `rows` rows of `k` values, loaded when it is new. -1 when
  // the directory has none that its manifest vouches for.
  int ProgramForRows(std::uint32_t rows, std::uint32_t k,
                     const std::string& npu_dir, std::string* error);

  // The program of a run with 4-bit weights, made when it is new.
  int LevelProgram(const LevelRun& run, std::string* error);

  // See NpuBackend.
  bool Submit(void* stream, std::span<const NpuRun> runs);
  // Queues `count` runs that read `a_id` and b_ids[i] and write c_ids[i].
  bool Submit(void* stream, int a_id, const int* b_ids, const int* c_ids,
              int count, int program = 0);
  std::uint64_t Ticket() const noexcept;

  // Queues the wait for submission `ticket`: later GPU work in `stream` starts
  // when its runs are done, or after the time limit. False only when the wait
  // could not be queued; how it ended is in Healthy once the queue has passed
  // it.
  bool Wait(void* stream, std::uint64_t ticket);

  // The same without a host call where the GPU can do that, so WaitedSeconds
  // does not see it, and Healthy does not either: ask Settled for the last
  // ticket of a pass once the queue is empty.
  bool QueueWait(void* stream, std::uint64_t ticket);
  bool Settled(std::uint64_t ticket);

  // See NpuRuntime.
  double BusySeconds() const;
  double WaitedSeconds() const noexcept;

  // False once a run has failed or timed out: no result since then is right.
  bool Healthy() const noexcept;
  const std::string& LastError() const noexcept;

private:
  NpuGemm();

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace superroc::npu
