// gpu_runtime_copies_test: with the engine's defaults the GPU runtime registers
// no ordinary memory for a copy (src/core/gpu_runtime_environment.hpp says why
// that matters). The runtime's own copy log is the witness: the test starts
// itself twice, once with the defaults and once with the switch set back,
// where the same copies must show up as pinned. Without the second run a
// change of the log's wording would pass unnoticed.
#include <hip/hip_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gpu_runtime_environment.hpp"

namespace {

constexpr int kSkip = 77;
constexpr std::size_t kBytes = 5ULL << 20;  // over the runtime's 1 MiB

// Copies one pageable block to the device and back, on the default path and on
// a stream, which are the two forms the engine uses.
int Copies() {
  superroc::core::ApplyGpuRuntimeDefaults();
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    return kSkip;
  std::vector<std::uint8_t> from(kBytes), back(kBytes), again(kBytes);
  for (std::size_t i = 0; i < kBytes; ++i)
    from[i] = static_cast<std::uint8_t>(i * 7 + (i >> 12));
  void* device = nullptr;
  hipStream_t stream = nullptr;
  const bool copied =
      hipMalloc(&device, kBytes) == hipSuccess &&
      hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess &&
      hipMemcpy(device, from.data(), kBytes, hipMemcpyHostToDevice) ==
          hipSuccess &&
      hipMemcpy(back.data(), device, kBytes, hipMemcpyDeviceToHost) ==
          hipSuccess &&
      hipMemcpyAsync(again.data(), device, kBytes, hipMemcpyDeviceToHost,
                     stream) == hipSuccess &&
      hipStreamSynchronize(stream) == hipSuccess;
  if (stream != nullptr)
    (void)hipStreamDestroy(stream);
  (void)hipFree(device);
  return copied && back == from && again == from ? 0 : 1;
}

struct Count {
  int code{-1};
  int pinned{};
  int staged{};
};

Count Run(const std::string& self, const char* setting) {
  const std::string command =
      std::string(
          "env -u GPU_PINNED_MIN_XFER_SIZE "
          "-u HSA_USERPTR_FOR_PAGED_MEM AMD_LOG_LEVEL=5 "
          "AMD_LOG_MASK=256 ") +
      setting + " '" + self + "' copies 2>&1";
  Count count;
  std::unique_ptr<FILE, int (*)(FILE*)> pipe(popen(command.c_str(), "r"),
                                             pclose);
  if (!pipe)
    return count;
  char line[4096];
  while (std::fgets(line, sizeof line, pipe.get()) != nullptr) {
    count.pinned += std::strstr(line, "HSA Copy Using Pinned") != nullptr;
    count.staged += std::strstr(line, "HSA Copy Using Staging") != nullptr;
  }
  const int status = pclose(pipe.release());
  if (WIFEXITED(status))
    count.code = WEXITSTATUS(status);
  return count;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string_view(argv[1]) == "copies")
    return Copies();
  char self[4096];
  const auto length = readlink("/proc/self/exe", self, sizeof self - 1);
  if (length <= 0)
    return 1;
  self[length] = '\0';
  const auto engine = Run(self, "");
  if (engine.code == kSkip) {
    std::printf("SKIP no GPU\n");
    return kSkip;
  }
  const auto set_back = Run(self, "GPU_PINNED_MIN_XFER_SIZE=1");
  std::printf("engine defaults: rc %d, %d pinned, %d staged\n", engine.code,
              engine.pinned, engine.staged);
  std::printf("set back to 1 MiB: rc %d, %d pinned, %d staged\n", set_back.code,
              set_back.pinned, set_back.staged);
  const bool ok = engine.code == 0 && engine.pinned == 0 &&
                  engine.staged >= 3 && set_back.code == 0 &&
                  set_back.pinned >= 3;
  std::printf(ok ? "PASS\n" : "FAIL\n");
  return ok ? 0 : 1;
}
