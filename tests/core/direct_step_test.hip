// direct_step_test: a reply step built on the fly must give the same
// results as the same launches on the HIP stream: chains where each
// launch reads what the one before wrote, copies, memsets, a scratch
// kernel in the middle, a full ring, an exception between two launches
// and two threads with one step each.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/core/hip/direct_step.hpp"

namespace {

constexpr int kSkip = 77;

void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}
void Require(bool ok, const std::string& message) {
  if (!ok)
    throw std::runtime_error(message);
}

__global__ void Bump(std::uint32_t* value, std::uint32_t add) {
  if (threadIdx.x == 0 && blockIdx.x == 0)
    *value += add;
}
__global__ void Scale(std::uint32_t* value, std::uint32_t mul) {
  if (threadIdx.x == 0 && blockIdx.x == 0)
    *value *= mul;
}
// A large local array the compiler cannot keep in registers: this
// kernel needs scratch, so a list cannot take it.
__global__ void Scratch(std::uint32_t* value, std::uint32_t add) {
  volatile std::uint32_t buf[128];
  for (unsigned i = 0; i < 128; ++i)
    buf[i] = add + i;
  std::uint32_t sum = 0;
  for (unsigned i = 0; i < 128; ++i)
    sum += buf[i];
  if (threadIdx.x == 0 && blockIdx.x == 0)
    *value += sum;
}

struct Big {
  std::uint64_t words[128];
};
__global__ void BigBump(std::uint32_t* value, Big big) {
  if (threadIdx.x == 0 && blockIdx.x == 0)
    *value += static_cast<std::uint32_t>(big.words[0]);
}

struct Buffers {
  hipStream_t stream{nullptr};
  std::uint32_t* value{nullptr};
  std::uint32_t* copy{nullptr};
};

// One chain against `want`, run inside a step (the switch on) or plain
// (off): both must land on the same numbers.
std::uint32_t Chain(const Buffers& b, bool stepped) {
  std::uint32_t seed = 7;
  Check(hipMemcpyAsync(b.value, &seed, sizeof(seed), hipMemcpyHostToDevice,
                       b.stream));
  Check(hipStreamSynchronize(b.stream));
  std::uint32_t want = seed;
  std::uint32_t mid = 0;
  {
    std::optional<superroc::hip::DirectStep> step;
    if (stepped)
      step.emplace(b.stream);
    Bump<<<1, 32, 0, b.stream>>>(b.value, 3);
    want += 3;
    Scale<<<1, 32, 0, b.stream>>>(b.value, 2);
    want *= 2;
    // A small device copy and fills stay in the list.
    Check(hipMemcpyAsync(b.copy, b.value, sizeof(std::uint32_t),
                         hipMemcpyDeviceToDevice, b.stream));
    Check(hipMemsetAsync(b.copy + 1, 0, sizeof(std::uint32_t), b.stream));
    Check(hipMemsetD32Async(b.copy + 2, 9, 1, b.stream));
    // A scratch kernel in the middle goes through the library.
    Scratch<<<1, 32, 0, b.stream>>>(b.value, 1);
    want += 128 * 1 + (127 * 128) / 2;
    Bump<<<1, 32, 0, b.stream>>>(b.value, 5);
    want += 5;
    // An exception between two launches changes nothing.
    try {
      throw std::runtime_error("between launches");
    } catch (const std::runtime_error&) {
    }
    Bump<<<1, 32, 0, b.stream>>>(b.value, 1);
    want += 1;
    // A host read inside the step sees the chain so far.
    Check(hipMemcpyAsync(&mid, b.value, sizeof(mid), hipMemcpyDeviceToHost,
                         b.stream));
    Check(hipStreamSynchronize(b.stream));
    Require(mid == want, "mid chain value");
    // Enough small launches to fill the list ring.
    for (unsigned i = 0; i < 20000; ++i) {
      Bump<<<1, 32, 0, b.stream>>>(b.value, 1);
      ++want;
    }
    // Enough large argument segments to fill the argument ring.
    Big big{};
    big.words[0] = 2;
    for (unsigned i = 0; i < 5000; ++i) {
      BigBump<<<1, 32, 0, b.stream>>>(b.value, big);
      want += 2;
    }
  }
  Check(hipStreamSynchronize(b.stream));
  std::uint32_t out = 0;
  Check(hipMemcpy(&out, b.value, sizeof(out), hipMemcpyDeviceToHost));
  std::uint32_t copied[3]{};
  Check(hipMemcpy(copied, b.copy, sizeof(copied), hipMemcpyDeviceToHost));
  Require(copied[0] == (seed + 3) * 2 && copied[1] == 0 && copied[2] == 9,
          "copy and fill results");
  Require(out == want, "chain result " + std::to_string(out) + " want " +
                           std::to_string(want));
  return out;
}

// An exception that leaves the step still flushes it (destructor).
std::uint32_t Unwind(const Buffers& b) {
  std::uint32_t seed = 40;
  Check(hipMemcpy(b.value, &seed, sizeof(seed), hipMemcpyHostToDevice));
  try {
    superroc::hip::DirectStep step(b.stream);
    Bump<<<1, 32, 0, b.stream>>>(b.value, 2);
    throw std::runtime_error("leaving the step");
  } catch (const std::runtime_error&) {
  }
  std::uint32_t out = 0;
  Check(hipMemcpy(&out, b.value, sizeof(out), hipMemcpyDeviceToHost));
  Require(out == 42, "unwound step result");
  return out;
}

Buffers MakeBuffers() {
  Buffers b;
  Check(hipStreamCreateWithFlags(&b.stream, hipStreamNonBlocking));
  Check(hipMalloc(&b.value, sizeof(std::uint32_t)));
  Check(hipMalloc(&b.copy, 3 * sizeof(std::uint32_t)));
  // Load this module once so its kernels can be found by name.
  std::uint32_t seed = 0;
  Check(hipMemcpyAsync(b.value, &seed, sizeof(seed), hipMemcpyHostToDevice,
                       b.stream));
  Bump<<<1, 32, 0, b.stream>>>(b.value, 0);
  Scale<<<1, 32, 0, b.stream>>>(b.value, 1);
  Big big{};
  BigBump<<<1, 32, 0, b.stream>>>(b.value, big);
  Scratch<<<1, 32, 0, b.stream>>>(b.value, 0);
  Check(hipStreamSynchronize(b.stream));
  return b;
}

void FreeBuffers(const Buffers& b) {
  (void)hipFree(b.value);
  (void)hipFree(b.copy);
  (void)hipStreamDestroy(b.stream);
}

int Run() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices != 1)
    return kSkip;
  const Buffers b = MakeBuffers();
  setenv("SUPERROC_DIRECT_STEP", "1", 1);
  const std::uint32_t on = Chain(b, true);
  const std::uint32_t unwound = Unwind(b);
  unsetenv("SUPERROC_DIRECT_STEP");
  const std::uint32_t off = Chain(b, false);
  Require(on == off, "switch on and off disagree");
  Require(unwound == 42, "unwind");
  // Two threads, one step each on its own stream.
  setenv("SUPERROC_DIRECT_STEP", "1", 1);
  std::uint32_t results[2]{};
  std::string errors[2];
  std::thread threads[2];
  for (unsigned t = 0; t < 2; ++t) {
    threads[t] = std::thread([&, t] {
      try {
        const Buffers own = MakeBuffers();
        results[t] = Chain(own, true);
        FreeBuffers(own);
      } catch (const std::exception& error) {
        errors[t] = error.what();
      }
    });
  }
  for (auto& thread : threads)
    thread.join();
  unsetenv("SUPERROC_DIRECT_STEP");
  Require(errors[0].empty() && errors[1].empty(),
          "thread failure: " + errors[0] + errors[1]);
  Require(results[0] == on && results[1] == on, "thread results disagree");
  FreeBuffers(b);
  std::printf("PASS on=%u off=%u threads agree\n", on, off);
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
