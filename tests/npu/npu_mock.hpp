// Stands in for the NPU in the CPU tests: writes down what it was asked and
// answers what the test wants.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "src/npu/npu_backend.hpp"

namespace superroc::npu::test {

class MockNpuBackend final : public NpuBackend {
public:
  void SetRunTimeout(std::uint32_t timeout_ms) override {
    run_timeout_ms = timeout_ms;
  }

  bool Open(const std::string& xclbin, const std::string& insts,
            std::string* error) override {
    opened = true;
    if (open_observer)
      *open_observer = true;
    open_xclbin = xclbin;
    open_insts = insts;
    if (!open_succeeds) {
      if (error != nullptr) {
        *error = "the mock backend refuses to open";
      }
      return false;
    }
    return true;
  }

  int AddProgram(const std::string& insts, std::string* error) override {
    if (!add_program_succeeds) {
      if (error != nullptr) {
        *error = "the mock backend refuses the program";
      }
      return -1;
    }
    programs.push_back(insts);
    return static_cast<int>(programs.size());
  }

  int AddProgram(const LevelRun& run, std::string* error) override {
    level_runs.push_back(run);
    return AddProgram(std::string("made"), error);
  }

  int NewBuffer(std::size_t bytes, std::string* error) override {
    if (!new_buffer_succeeds) {
      if (error != nullptr) {
        *error = "the mock backend refuses the buffer";
      }
      return -1;
    }
    buffers.push_back(bytes);
    return static_cast<int>(buffers.size()) - 1;
  }

  void* Host(int id) const override { return host_of(id); }
  void* Device(int id) const override { return host_of(id); }

  bool FinalizeWeights(int id) override {
    finalized.push_back(id);
    return finalize_succeeds;
  }

  void FreeBuffer(int id) override { freed.push_back(id); }

  bool Submit(void* stream, const NpuRun* runs, int count) override {
    if (!submit_succeeds) {
      return false;
    }
    last_stream = stream;
    last_runs.assign(runs, runs + count);
    ++submits;
    return true;
  }

  RunStatus Wait(std::uint64_t ticket, std::uint32_t timeout_ms) override {
    last_ticket = ticket;
    last_wait_timeout_ms = timeout_ms;
    ++waits;
    return wait_status;
  }

  std::uint64_t Ticket() const override { return submits; }
  double BusySeconds() const override { return busy_seconds; }

  // What the test wants the mock to do.
  bool open_succeeds{true};
  bool add_program_succeeds{true};
  bool new_buffer_succeeds{true};
  bool finalize_succeeds{true};
  bool submit_succeeds{true};
  RunStatus wait_status{RunStatus::Completed};
  double busy_seconds{0.0};

  // What the mock was asked to do.
  bool opened{false};
  bool* open_observer{nullptr};
  std::string open_xclbin;
  std::string open_insts;
  std::vector<std::string> programs;
  std::vector<LevelRun> level_runs;
  std::vector<std::size_t> buffers;
  std::vector<int> finalized;
  std::vector<int> freed;
  int submits{0};
  int waits{0};
  std::uint64_t last_ticket{0};
  std::uint32_t run_timeout_ms{0};
  std::uint32_t last_wait_timeout_ms{0};
  void* last_stream{nullptr};
  std::vector<NpuRun> last_runs;

private:
  static void* host_of(int id) {
    return reinterpret_cast<void*>(static_cast<std::uintptr_t>(id) + 1);
  }
};

}  // namespace superroc::npu::test
