// A prompt pass that its request cancels ends within the layers already queued.
// The layers here are host functions on a GPU stream that sleep, so the queue
// is as slow as a large model's without one.
#include "src/core/hip/pass_pacer.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <thread>

namespace {

using superroc::hip::PassPacer;

constexpr std::uint32_t kLayers = 40;
constexpr std::uint32_t kAhead = 8;

void Expect(bool condition, const char* what) {
  if (!condition) {
    std::cerr << "FAIL " << what << '\n';
    std::exit(1);
  }
}

void HipOk(hipError_t status) {
  Expect(status == hipSuccess, hipGetErrorString(status));
}

std::atomic<std::uint32_t> layers_run{0};

void RunLayer(void*) {
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  ++layers_run;
}

struct Pass {
  std::uint32_t queued{0};
  std::uint32_t most_ahead{0};
  PassPacer::Go end{PassPacer::Go::kOn};
};

Pass RunPass(PassPacer& pacer, hipStream_t stream) {
  layers_run = 0;
  Pass pass;
  for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
    pass.end = pacer.BeforeLayer(layer, stream);
    if (pass.end != PassPacer::Go::kOn)
      break;
    HipOk(hipLaunchHostFunc(stream, RunLayer, nullptr));
    ++pass.queued;
    const auto run = layers_run.load();
    pass.most_ahead = std::max(pass.most_ahead, pass.queued - run);
  }
  HipOk(hipStreamSynchronize(stream));
  Expect(layers_run == pass.queued, "every queued layer ran");
  return pass;
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP pass_pacer_test: no GPU\n";
    return 77;
  }
  hipStream_t stream = nullptr;
  HipOk(hipStreamCreate(&stream));
  {
    PassPacer pacer;
    const auto free = RunPass(pacer, stream);
    Expect(free.queued == kLayers && free.most_ahead > kAhead,
           "without a check the host queues the pass ahead of the GPU");

    pacer.SetCheck([] { return false; });
    const auto paced = RunPass(pacer, stream);
    Expect(paced.queued == kLayers && paced.most_ahead <= kAhead,
           "with a check the host stays eight layers ahead at most");

    pacer.SetCheck([] { return layers_run.load() >= 6; });
    for (int round = 0; round < 3; ++round) {
      const auto cancelled = RunPass(pacer, stream);
      Expect(cancelled.end == PassPacer::Go::kCancelled &&
                 cancelled.queued <= 6 + kAhead,
             "a cancelled pass ends within the layers already queued");
    }
    pacer.SetCheck({});
    Expect(RunPass(pacer, stream).queued == kLayers,
           "a pass after a cancelled one runs whole");
  }
  HipOk(hipStreamDestroy(stream));
  std::cout << "PASS pass_pacer_test\n";
  return 0;
}
