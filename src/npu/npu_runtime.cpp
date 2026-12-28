#include "src/npu/npu_runtime.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <utility>

namespace superroc::npu {
namespace {

// A run that failed or timed out may still be going on in the device, so the
// NPU stays off for the rest of the process.
std::atomic<bool> g_process_quarantined{false};
std::mutex g_quarantine_mutex;
std::string g_quarantine_reason;

}  // namespace

NpuRuntime::NpuRuntime() = default;
NpuRuntime::~NpuRuntime() = default;

std::unique_ptr<NpuRuntime> NpuRuntime::Create(
    std::unique_ptr<NpuBackend> backend, const Options& options,
    const PlatformFacts& facts, std::string* error) {
  auto fail = [&](const std::string& message) -> std::unique_ptr<NpuRuntime> {
    if (error != nullptr) {
      *error = message;
    }
    return nullptr;
  };
  if (backend == nullptr) {
    return fail("no NPU backend");
  }
  if (ProcessQuarantined()) {
    std::string reason;
    {
      const std::lock_guard<std::mutex> lock(g_quarantine_mutex);
      reason = g_quarantine_reason;
    }
    return fail("the NPU failed earlier in this process: " + reason);
  }
  // Before the device is opened: on an unfixed platform the NPU and the GPU
  // working at the same time can freeze the whole machine.
  const OverlapVerdict verdict = MayOverlapNpuAndGpu(facts);
  if (backend->OpensDevice() && verdict != OverlapVerdict::Allowed) {
    return fail(VerdictExplanation(verdict));
  }
  auto runtime = std::unique_ptr<NpuRuntime>(new NpuRuntime());
  runtime->options_ = options;
  backend->SetRunTimeout(options.timeout_ms);
  if (!backend->Open(options.xclbin, options.insts, error)) {
    return nullptr;
  }
  runtime->observation_.Attach(backend->OpensDevice());
  runtime->backend_ = std::move(backend);
  return runtime;
}

bool NpuRuntime::ProcessQuarantined() noexcept {
  return g_process_quarantined.load(std::memory_order_acquire);
}

void NpuRuntime::ResetProcessQuarantineForTests() noexcept {
  {
    const std::lock_guard<std::mutex> lock(g_quarantine_mutex);
    g_quarantine_reason.clear();
  }
  g_process_quarantined.store(false, std::memory_order_release);
}

void NpuRuntime::Quarantine(const std::string& reason) {
  observation_.Failed();
  {
    const std::lock_guard<std::mutex> lock(g_quarantine_mutex);
    // Publish the first error once, before another thread can observe failure.
    if (healthy_) {
      last_error_ = reason;
      healthy_ = false;
    }
    if (g_quarantine_reason.empty()) {
      g_quarantine_reason = reason;
      std::fprintf(stderr, "NPU: off for the rest of the process: %s\n",
                   reason.c_str());
    }
  }
  g_process_quarantined.store(true, std::memory_order_release);
}

bool NpuRuntime::Refused(std::string* error) const {
  if (Healthy()) {
    return false;
  }
  if (error != nullptr) {
    *error = "the NPU is unavailable: " + LastError();
  }
  return true;
}

int NpuRuntime::NewBuffer(std::size_t bytes, std::string* error) {
  return Refused(error) ? -1 : backend_->NewBuffer(bytes, error);
}

void* NpuRuntime::Host(int id) const {
  return backend_->Host(id);
}

void* NpuRuntime::Device(int id) const {
  return backend_->Device(id);
}

void NpuRuntime::FreeBuffer(int id) {
  // After a failure a late run may still use it.
  if (Healthy()) {
    backend_->FreeBuffer(id);
  }
}

bool NpuRuntime::FinalizeWeights(int id) {
  if (!Healthy()) {
    return false;
  }
  if (!backend_->FinalizeWeights(id)) {
    Quarantine("the NPU failed to publish a weight buffer");
    return false;
  }
  return true;
}

int NpuRuntime::AddProgram(const std::string& insts, std::string* error) {
  return Refused(error) ? -1 : backend_->AddProgram(insts, error);
}

int NpuRuntime::AddProgram(const LevelRun& run, std::string* error) {
  return Refused(error) ? -1 : backend_->AddProgram(run, error);
}

bool NpuRuntime::Submit(void* stream, const NpuRun* runs, int count) {
  if (!Healthy()) {
    return false;
  }
  if (!backend_->Submit(stream, runs, count)) {
    Quarantine("the NPU refused a submission");
    return false;
  }
  return true;
}

bool NpuRuntime::Wait(std::uint64_t ticket) {
  // A peer can close admission while our own ticket is in flight.
  // Drain that ticket before the GPU reuses its buffers.
  if (!healthy_) {
    return false;
  }
  const auto start = std::chrono::steady_clock::now();
  const RunStatus status = backend_->Wait(ticket, options_.timeout_ms);
  // One queue waits at a time, so nothing else writes this.
  waited_ = waited_ + std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - start)
                          .count();
  switch (status) {
    case RunStatus::Completed:
      if (!Healthy())
        return false;
      observation_.Completed();
      return true;
    case RunStatus::TimedOut:
      Quarantine("the NPU run timed out after " +
                 std::to_string(options_.timeout_ms) + " ms");
      return false;
    case RunStatus::Failed:
      Quarantine("the NPU run failed");
      return false;
  }
  Quarantine("the NPU run failed");
  return false;
}

bool NpuRuntime::QueueWait(void* stream, std::uint64_t ticket) {
  return Healthy() && backend_->QueueWait(stream, ticket);
}

double NpuRuntime::BusySeconds() const {
  return backend_->BusySeconds();
}

bool NpuRuntime::Healthy() const noexcept {
  return !Quarantined();
}

bool NpuRuntime::Quarantined() const noexcept {
  return !healthy_ || ProcessQuarantined();
}

const std::string& NpuRuntime::LastError() const noexcept {
  static const std::string peer_error = "another NPU runtime failed";
  static const std::string no_error;
  if (!healthy_)
    return last_error_;
  return ProcessQuarantined() ? peer_error : no_error;
}

std::uint64_t NpuRuntime::Ticket() const noexcept {
  return backend_ != nullptr ? backend_->Ticket() : 0;
}

}  // namespace superroc::npu
