// direct_pm4_test: one stored step run 100 times as packets and as a
// command list must agree, while the value its arguments point at
// changes every run (the way callers vary a replayed step today).
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

#include "src/core/hip/direct_program.hpp"

namespace {

constexpr int kSkip = 77;

void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}
void Require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

__global__ void Bump(std::uint32_t* value, std::uint32_t add) {
  if (threadIdx.x == 0 && blockIdx.x == 0) *value = *value + add;
}
__global__ void Scale(std::uint32_t* value, std::uint32_t mul) {
  if (threadIdx.x == 0 && blockIdx.x == 0) *value = *value * mul;
}

std::uint32_t Replay(superroc::hip::DirectProgram* program,
                     std::uint32_t* value, std::uint32_t seed) {
  Check(hipMemcpy(value, &seed, sizeof(seed), hipMemcpyHostToDevice));
  std::string error;
  Require(program->Launch(&error), "launch: " + error);
  Require(program->Wait(&error), "wait: " + error);
  std::uint32_t out = 0;
  Check(hipMemcpy(&out, value, sizeof(out), hipMemcpyDeviceToHost));
  return out;
}

int Run() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices != 1)
    return kSkip;
  std::uint32_t* value = nullptr;
  Check(hipMalloc(&value, sizeof(std::uint32_t)));
  hipStream_t stream = nullptr;
  Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  // Load this module once so its kernels can be found by name.
  Bump<<<1, 32, 0, stream>>>(value, 0);
  Check(hipStreamSynchronize(stream));
  hipGraph_t graph = nullptr;
  std::unique_ptr<superroc::hip::DirectProgram> packets;
  std::unique_ptr<superroc::hip::DirectProgram> listed;
  {
    superroc::hip::DirectNotes notes(stream);
    Check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    Bump<<<1, 32, 0, stream>>>(value, 3);
    Scale<<<1, 32, 0, stream>>>(value, 2);
    Check(hipStreamEndCapture(stream, &graph));
    Require(graph != nullptr, "capture produced no graph");
    std::string why;
    unsetenv("SUPERROC_DIRECT_PM4");
    packets = superroc::hip::DirectProgram::Build(graph, notes, stream,
                                                  &why);
    Require(packets != nullptr, "packet build: " + why);
    setenv("SUPERROC_DIRECT_PM4", "1", 1);
    listed = superroc::hip::DirectProgram::Build(graph, notes, stream,
                                                 &why);
    unsetenv("SUPERROC_DIRECT_PM4");
    Require(listed != nullptr, "list build: " + why);
  }
  Require(packets->size() == 2 && listed->size() == 2, "step shape");
  for (std::uint32_t run = 0; run < 100; ++run) {
    const std::uint32_t seed = 1000 + run * 7;
    const std::uint32_t want = (seed + 3) * 2;
    const std::uint32_t as_packets = Replay(packets.get(), value, seed);
    const std::uint32_t as_list = Replay(listed.get(), value, seed);
    if (as_packets != want || as_list != want) {
      std::printf("run %u: packets %u, list %u, want %u\n", run,
                  as_packets, as_list, want);
      return 1;
    }
  }
  (void)hipGraphDestroy(graph);
  (void)hipStreamDestroy(stream);
  (void)hipFree(value);
  std::printf("PASS 100 runs, both forms agree\n");
  return 0;
}

}  // namespace

int main() {
  try {
    return Run();
  } catch (const std::exception& error) {
    std::printf("FAIL %s\n", error.what());
    return 1;
  }
}
