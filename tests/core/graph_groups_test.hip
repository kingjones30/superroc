// graph_groups_test: a captured chain whose launches are regrouped by what
// they really read and write must give the chain's results, run after run.
#include <hip/hip_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "src/core/hip/direct_program.hpp"

namespace {

constexpr int kSkip = 77;
constexpr int kValues = 4096;

void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}
void Require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

// The compiler reports a pointer as read-only where it is restrict and const.
__global__ void Fill(std::uint32_t* __restrict__ out,
                     const std::uint32_t* __restrict__ seed,
                     std::uint32_t add) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < kValues) out[i] = *seed * 3u + add + i;
}
__global__ void Join(std::uint32_t* __restrict__ out,
                     const std::uint32_t* __restrict__ a,
                     const std::uint32_t* __restrict__ b) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < kValues) out[i] = a[i] * 5u + b[kValues - 1 - i];
}
__global__ void Grow(std::uint32_t* both) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < kValues) both[i] = both[i] * 7u + 1u;
}

int Run() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices != 1)
    return kSkip;
  std::uint32_t* seed = nullptr;
  std::uint32_t* a = nullptr;
  std::uint32_t* b = nullptr;
  std::uint32_t* c = nullptr;
  Check(hipMalloc(&seed, sizeof(std::uint32_t)));
  for (auto* p : {&a, &b, &c})
    Check(hipMalloc(p, kValues * sizeof(std::uint32_t)));
  const std::uint32_t zero = 0;
  Check(hipMemcpy(seed, &zero, sizeof(zero), hipMemcpyHostToDevice));
  hipStream_t stream = nullptr;
  Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  constexpr int kBlocks = kValues / 64;
  // The kernels are looked up in loaded modules.
  Fill<<<kBlocks, 64, 0, stream>>>(a, seed, 0);
  Check(hipStreamSynchronize(stream));

  hipGraph_t graph = nullptr;
  superroc::hip::GraphGroups found;
  {
    superroc::hip::DirectNotes notes(stream);
    Check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    Fill<<<kBlocks, 64, 0, stream>>>(a, seed, 11);  // beside the next one
    Fill<<<kBlocks, 64, 0, stream>>>(b, seed, 22);
    Join<<<kBlocks, 64, 0, stream>>>(c, a, b);      // after both
    Grow<<<kBlocks, 64, 0, stream>>>(c);            // after the join
    Grow<<<kBlocks, 64, 0, stream>>>(a);            // after the join's read
    Check(hipStreamEndCapture(stream, &graph));
    Require(graph != nullptr, "capture produced no graph");
    std::string why;
    Require(superroc::hip::GroupGraph(graph, notes, stream, &found, &why),
            "grouping: " + why);
  }
  std::fprintf(stderr, "launches %zu groups %zu\n", found.launches,
               found.groups);
  Require(found.launches == 5, "five launches expected");
  Require(found.groups == 3, "three groups expected");
  std::size_t edges = 0;
  Check(hipGraphGetEdges(graph, nullptr, nullptr, &edges));
  Require(edges == 4, "2 + 2 dependencies expected, found " +
                          std::to_string(edges));

  hipGraphExec_t program = nullptr;
  Check(hipGraphInstantiate(&program, graph, nullptr, nullptr, 0));
  std::array<std::uint32_t, kValues> out_a{};
  std::array<std::uint32_t, kValues> out_c{};
  for (std::uint32_t run = 1; run <= 200; ++run) {
    Check(hipMemcpy(seed, &run, sizeof(run), hipMemcpyHostToDevice));
    Check(hipGraphLaunch(program, stream));
    Check(hipStreamSynchronize(stream));
    Check(hipMemcpy(out_a.data(), a, sizeof(out_a), hipMemcpyDeviceToHost));
    Check(hipMemcpy(out_c.data(), c, sizeof(out_c), hipMemcpyDeviceToHost));
    for (std::uint32_t i = 0; i < kValues; ++i) {
      const std::uint32_t x = run * 3u + 11u + i;
      const std::uint32_t y = run * 3u + 22u + (kValues - 1u - i);
      Require(out_a[i] == x * 7u + 1u && out_c[i] == (x * 5u + y) * 7u + 1u,
              "run " + std::to_string(run) + " value " + std::to_string(i));
    }
  }
  Check(hipGraphExecDestroy(program));
  Check(hipGraphDestroy(graph));
  Check(hipStreamDestroy(stream));
  for (auto* p : {seed, a, b, c}) Check(hipFree(p));
  std::puts("graph_groups_test: 200 runs ok");
  return 0;
}

}  // namespace

int main() {
  try {
    return Run();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "graph_groups_test: %s\n", error.what());
    return 1;
  }
}
