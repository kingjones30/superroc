// The NPU itself, through its driver's library (XRT). Built as
// libsuperroc_npu.so, which the engine loads when it may use the NPU: neither
// the engine nor any other file here knows an XRT type.
#include <hip/hip_runtime.h>
#include <sys/prctl.h>
#include <sys/resource.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/npu/npu_backend.hpp"
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"

namespace superroc::npu {
namespace {

// "Run an instruction stream", for every program of this kind.
constexpr unsigned kOpcode = 3;
// The driver's queue holds this many runs without a change of its settings.
constexpr std::size_t kMaxInFlight = 4;

class XrtNpuBackend final : public NpuBackend {
public:
  ~XrtNpuBackend() override {
    {
      const std::lock_guard<std::mutex> lock(queue_mutex_);
      stop_ = true;
    }
    changed_.notify_all();
    if (worker_.joinable()) {
      worker_.join();
    }
    if (started_ != nullptr) {
      (void)hipHostFree(started_);
    }
    if (done_ != nullptr) {
      (void)hipFree(done_);
    }
    if (failed_) {
      // A run that is late may still write: stop it, and never give back what
      // it uses.
      for (auto& run : late_) {
        try {
          run.abort();
        } catch (const std::exception&) {
        }
      }
      new std::vector<xrt::run>(std::move(late_));
      new std::deque<Running>(std::move(in_flight_));
      new std::vector<Buffer>(std::move(buffers_));
      return;
    }
    for (const Buffer& buffer : buffers_) {
      if (buffer.host != nullptr) {
        (void)hipHostUnregister(buffer.host);
      }
    }
  }

  void SetRunTimeout(std::uint32_t timeout_ms) override {
    run_timeout_ms_ = timeout_ms;
  }

  bool Open(const std::string& xclbin, const std::string& insts,
            std::string* error) override {
    try {
      device_ = xrt::device(0u);
      const xrt::xclbin image{xclbin};
      device_.register_xclbin(image);
      context_ = xrt::hw_context(device_, image.get_uuid());
      kernel_ = xrt::kernel(context_, image.get_kernels().at(0).get_name());
    } catch (const std::exception& e) {
      *error = std::string("the NPU did not open: ") + e.what();
      return false;
    }
    if (!insts.empty() && AddProgram(insts, error) != 0) {
      return false;
    }
    OpenWords();
    worker_ = std::thread([this] { Loop(); });
    return true;
  }

  int AddProgram(const std::string& insts, std::string* error) override {
    std::ifstream file(insts, std::ios::binary | std::ios::ate);
    std::vector<char> data(file ? static_cast<std::size_t>(file.tellg()) : 0);
    file.seekg(0);
    if (data.empty() ||
        !file.read(data.data(), static_cast<std::streamsize>(data.size()))) {
      *error = "cannot read " + insts;
      return -1;
    }
    return AddStream(data.data(), data.size(), error);
  }

  int AddProgram(const LevelRun& run, std::string* error) override {
    const std::vector<std::uint32_t> words = LevelStream(run);
    if (words.empty()) {
      *error = "the NPU has no run of this shape";
      return -1;
    }
    return AddStream(words.data(), words.size() * sizeof(words[0]), error);
  }

  // The driver allocates the memory and the GPU maps it. The other way round,
  // the GPU's pinned memory handed to the driver, fails in a process that has a
  // model loaded.
  int NewBuffer(std::size_t bytes, std::string* error) override {
    try {
      Buffer buffer;
      buffer.bo = xrt::bo(device_, bytes, xrt::bo::flags::host_only,
                          kernel_.group_id(3));
      buffer.host = buffer.bo.map<void*>();
      // The system clears new memory through the processor's cache. Written
      // back later, those lines would land on the NPU's first results.
      buffer.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      const std::lock_guard<std::mutex> lock(state_mutex_);
      held_ += bytes;
      if (hipHostRegister(buffer.host, bytes, hipHostRegisterMapped) !=
          hipSuccess) {
        *error = "the GPU did not map the NPU's memory" + Limits();
        held_ -= bytes;
        return -1;
      }
      if (hipHostGetDevicePointer(&buffer.device, buffer.host, 0) !=
          hipSuccess) {
        *error = "the GPU has no address for the NPU's memory";
        (void)hipHostUnregister(buffer.host);
        held_ -= bytes;
        return -1;
      }
      buffers_.push_back(std::move(buffer));
      return static_cast<int>(buffers_.size()) - 1;
    } catch (const std::exception& e) {
      *error = e.what() + Limits();
      return -1;
    }
  }

  void* Host(int id) const override {
    const std::lock_guard<std::mutex> lock(state_mutex_);
    return buffers_.at(static_cast<std::size_t>(id)).host;
  }

  void* Device(int id) const override {
    const std::lock_guard<std::mutex> lock(state_mutex_);
    return buffers_.at(static_cast<std::size_t>(id)).device;
  }

  void FreeBuffer(int id) override {
    const std::lock_guard<std::mutex> lock(state_mutex_);
    Buffer& buffer = buffers_.at(static_cast<std::size_t>(id));
    if (buffer.host != nullptr) {
      (void)hipHostUnregister(buffer.host);
      held_ -= buffer.bo.size();
      buffer = Buffer{};
    }
  }

  bool FinalizeWeights(int id) override {
    try {
      const std::lock_guard<std::mutex> lock(state_mutex_);
      buffers_.at(static_cast<std::size_t>(id))
          .bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      return true;
    } catch (const std::exception&) {
      return false;
    }
  }

  bool Submit(void* stream, const NpuRun* runs, int count) override {
    if (failed_) {
      return false;
    }
    auto call = std::make_unique<Call>();
    {
      // Handles, so that the runs need no lock and the GPU's work can be queued
      // while they go on.
      const std::lock_guard<std::mutex> lock(state_mutex_);
      const auto bo = [this](int id) {
        return buffers_.at(static_cast<std::size_t>(id)).bo;
      };
      call->self = this;
      for (int i = 0; i < count; ++i) {
        const NpuRun& run = runs[i];
        Step step{programs_.at(static_cast<std::size_t>(run.program)),
                  bo(run.input), bo(run.weights), bo(run.result)};
        for (int j = 0; j < count; ++j) {
          // The input goes to the device once, before the first run that
          // reads it: an earlier run of this call reads the same buffer, or
          // one writes it and its value is the one that counts. A result
          // that a later run reads is not for the GPU.
          step.fresh_input &= j >= i || (runs[j].input != run.input &&
                                         runs[j].result != run.input);
          step.for_gpu &= j <= i || runs[j].input != run.result;
        }
        call->steps.push_back(std::move(step));
      }
    }
    call->ticket = submitted_ + 1;
    if (started_ != nullptr) {
      // The GPU says by itself that the work before this call is done. A slot
      // that holds a later ticket has seen this one too.
      if (hipStreamWriteValue64(static_cast<hipStream_t>(stream),
                                started_ + call->ticket % kStartWords,
                                call->ticket, 0) != hipSuccess) {
        return false;
      }
      {
        const std::lock_guard<std::mutex> lock(queue_mutex_);
        queue_.push_back(std::move(*call));
      }
      changed_.notify_all();
      ++submitted_;
      return true;
    }
    if (hipLaunchHostFunc(
            static_cast<hipStream_t>(stream),
            [](void* data) {
              const std::unique_ptr<Call> call(static_cast<Call*>(data));
              XrtNpuBackend& self = *call->self;
              {
                const std::lock_guard<std::mutex> lock(self.queue_mutex_);
                self.queue_.push_back(std::move(*call));
              }
              self.changed_.notify_all();
            },
            call.get()) != hipSuccess) {
      return false;
    }
    (void)call.release();
    ++submitted_;
    return true;
  }

  RunStatus Wait(std::uint64_t ticket, std::uint32_t timeout_ms) override {
    std::unique_lock<std::mutex> lock(queue_mutex_);
    const bool done =
        changed_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                          [&] { return failed_ || completed_ >= ticket; });
    return failed_ ? RunStatus::Failed
           : done  ? RunStatus::Completed
                   : RunStatus::TimedOut;
  }

  bool QueueWait(void* stream, std::uint64_t ticket) override {
    return done_ != nullptr && !failed_ &&
           hipStreamWaitValue64(static_cast<hipStream_t>(stream), done_, ticket,
                                hipStreamWaitValueGte,
                                ~std::uint64_t{0}) == hipSuccess;
  }

  std::uint64_t Ticket() const override { return submitted_; }
  double BusySeconds() const override { return busy_; }

private:
  struct Program {
    xrt::bo instructions;
    std::size_t words{0};
  };
  struct Buffer {
    xrt::bo bo;
    void* host{nullptr};
    void* device{nullptr};
  };
  struct Step {
    Program program;
    xrt::bo input;
    xrt::bo weights;
    xrt::bo result;
    bool fresh_input{true};
    bool for_gpu{true};
  };
  struct Running {
    xrt::run run;
    xrt::bo result;
    bool for_gpu{true};
  };
  struct Call {
    XrtNpuBackend* self{nullptr};
    std::uint64_t ticket{0};
    std::vector<Step> steps;
  };

  // Words for the hand-over between the GPU's queue and the worker. Without
  // them both sides go through host calls, which take the queue tens of
  // microseconds each and more when the threads behind them sleep.
  static constexpr std::size_t kStartWords = 1024;
  void OpenWords() {
    const char* calls = std::getenv("SUPERROC_NPU_HOST_CALLS");
    int waits = 0;
    if ((calls != nullptr && calls[0] == '1') ||
        hipDeviceGetAttribute(&waits, hipDeviceAttributeCanUseStreamWaitValue,
                              0) != hipSuccess ||
        waits != 1) {
      return;
    }
    void* words = nullptr;
    if (hipHostMalloc(&words, kStartWords * sizeof(std::uint64_t),
                      hipHostMallocCoherent) != hipSuccess) {
      return;
    }
    std::memset(words, 0, kStartWords * sizeof(std::uint64_t));
    started_ = static_cast<std::uint64_t*>(words);
    void* signal = nullptr;
    if (hipExtMallocWithFlags(&signal, sizeof(std::uint64_t),
                              hipMallocSignalMemory) == hipSuccess) {
      done_ = static_cast<std::uint64_t*>(signal);
      __atomic_store_n(done_, std::uint64_t{0}, __ATOMIC_RELEASE);
    }
  }

  // The worker looks for a short while, then naps between looks: a call is
  // queued long before the GPU gets to it.
  // False when the backend is going away and the call never got its start.
  bool AwaitStart(std::uint64_t ticket) {
    const std::uint64_t* word = started_ + ticket % kStartWords;
    for (int look = 0; __atomic_load_n(word, __ATOMIC_ACQUIRE) < ticket;
         ++look) {
      if (look < 64) {
        std::this_thread::yield();
        continue;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(10));
      if (look % 256 == 0) {
        const std::lock_guard<std::mutex> lock(queue_mutex_);
        if (stop_) {
          return false;
        }
      }
    }
    return true;
  }

  int AddStream(const void* stream, std::size_t bytes, std::string* error) {
    try {
      Program program;
      program.words = bytes / sizeof(std::uint32_t);
      program.instructions = xrt::bo(device_, bytes, xrt::bo::flags::cacheable,
                                     kernel_.group_id(1));
      std::memcpy(program.instructions.map<void*>(), stream, bytes);
      program.instructions.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      const std::lock_guard<std::mutex> lock(state_mutex_);
      programs_.push_back(std::move(program));
      return static_cast<int>(programs_.size()) - 1;
    } catch (const std::exception& e) {
      *error = std::string("the NPU did not take a program: ") + e.what();
      return -1;
    }
  }

  // What a refused allocation usually comes from.
  std::string Limits() const {
    rlimit limit{};
    (void)getrlimit(RLIMIT_MEMLOCK, &limit);
    return " (" + std::to_string(held_ >> 20) +
           " MiB held, limit for locked "
           "memory: " +
           (limit.rlim_cur == RLIM_INFINITY
                ? "none"
                : std::to_string(limit.rlim_cur >> 20) + " MiB") +
           ")";
  }

  void Loop() {
    (void)prctl(PR_SET_TIMERSLACK, 1000UL, 0, 0, 0);
    for (;;) {
      Call call;
      {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        changed_.wait(lock, [&] { return stop_ || !queue_.empty(); });
        if (queue_.empty()) {
          return;
        }
        call = std::move(queue_.front());
        queue_.pop_front();
      }
      const bool started =
          started_ == nullptr || failed_ || AwaitStart(call.ticket);
      if (!failed_ && started) {
        const auto start = std::chrono::steady_clock::now();
        Run(call);
        busy_ = busy_ + std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - start)
                            .count();
      }
      {
        const std::lock_guard<std::mutex> lock(queue_mutex_);
        ++completed_;
        if (done_ != nullptr && !failed_) {
          __atomic_store_n(done_, completed_, __ATOMIC_RELEASE);
        }
      }
      changed_.notify_all();
    }
  }

  void Run(Call& call) {
    try {
      // The runs of one call may share an input buffer: it goes to the device
      // once, here, before the first of them starts, and never between their
      // launches.
      for (Step& step : call.steps) {
        if (step.fresh_input) {
          step.input.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
      }
      for (Step& step : call.steps) {
        if (in_flight_.size() == kMaxInFlight) {
          FinishOldest();
        }
        if (failed_) {
          break;
        }
        in_flight_.push_back(
            {kernel_(kOpcode, step.program.instructions, step.program.words,
                     step.input, step.weights, step.result),
             step.result, step.for_gpu});
      }
      while (!in_flight_.empty() && !failed_) {
        FinishOldest();
      }
    } catch (const std::exception& e) {
      Fail(e.what());
    }
  }

  // Without a limit of its own, a run that hangs would hold the GPU's queue
  // until the driver gives up, a minute and a half later.
  void FinishOldest() {
    auto [run, result, for_gpu] = std::move(in_flight_.front());
    in_flight_.pop_front();
    if (run.wait(std::chrono::milliseconds(run_timeout_ms_)) !=
        ERT_CMD_STATE_COMPLETED) {
      late_.push_back(std::move(run));
      Fail("a run did not finish in " + std::to_string(run_timeout_ms_) +
           " ms");
      return;
    }
    if (for_gpu) {
      result.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    }
  }

  void Fail(const std::string& reason) {
    std::fprintf(stderr, "NPU: %s\n", reason.c_str());
    const std::lock_guard<std::mutex> lock(queue_mutex_);
    failed_ = true;
    if (done_ != nullptr) {
      // No queue waits for an NPU that is out.
      __atomic_store_n(done_, std::uint64_t{INT64_MAX}, __ATOMIC_RELEASE);
    }
  }

  xrt::device device_;
  xrt::hw_context context_;
  xrt::kernel kernel_;
  std::uint32_t run_timeout_ms_{8000};

  mutable std::mutex state_mutex_;
  std::vector<Program> programs_;
  std::vector<Buffer> buffers_;
  std::size_t held_{0};

  // Only the worker uses these two while it runs.
  std::deque<Running> in_flight_;
  std::vector<xrt::run> late_;

  std::mutex queue_mutex_;
  std::condition_variable changed_;
  std::deque<Call> queue_;
  std::uint64_t completed_{0};
  bool stop_{false};
  std::uint64_t* started_{nullptr};  // written by the GPU, read by the worker
  std::uint64_t* done_{nullptr};     // written by the worker, read by the GPU
  std::atomic<bool> failed_{false};
  std::atomic<std::uint64_t> submitted_{0};
  std::atomic<double> busy_{0.0};  // written by the worker only
  std::thread worker_;
};

}  // namespace
}  // namespace superroc::npu

extern "C" __attribute__((visibility("default"))) int
superroc_npu_plugin_abi() {
  return superroc::npu::kNpuPluginAbi;
}

extern "C" __attribute__((visibility("default"))) superroc::npu::NpuBackend*
superroc_npu_create_backend(int abi) {
  return abi == superroc::npu::kNpuPluginAbi
             ? new superroc::npu::XrtNpuBackend()
             : nullptr;
}
