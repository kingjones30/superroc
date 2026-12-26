#ifndef SUPERROC_CORE_HIP_PASS_PACER_HPP_
#define SUPERROC_CORE_HIP_PASS_PACER_HPP_

#include <hip/hip_runtime.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <thread>
#include <utility>

namespace superroc::hip {

/// Lets a prompt pass end early when its request is cancelled. The host queues
/// the layers of a pass much faster than the GPU runs them, so a check between
/// layers alone comes too late: the whole pass is queued by then. With a check
/// installed the host stays at most eight layers ahead.
class PassPacer {
public:
  enum class Go { kOn, kCancelled, kFailed };

  PassPacer() = default;
  PassPacer(const PassPacer&) = delete;
  PassPacer& operator=(const PassPacer&) = delete;
  ~PassPacer() {
    for (auto& event : events_) {
      if (event != nullptr)
        (void)hipEventDestroy(event);
    }
  }

  void SetCheck(std::function<bool()> check) { check_ = std::move(check); }

  /// Before layer `layer` of a pass on `stream`. After kCancelled what is
  /// queued still runs; the caller waits for it before it reuses the state.
  [[nodiscard]] Go BeforeLayer(std::uint32_t layer, hipStream_t stream) {
    if (!check_)
      return Go::kOn;
    if (check_())
      return Go::kCancelled;
    if (layer == 0 || layer % kGroup != 0)
      return Go::kOn;
    const auto slot = (layer / kGroup - 1) % events_.size();
    if (events_[slot] == nullptr &&
        hipEventCreateWithFlags(&events_[slot], hipEventDisableTiming) !=
            hipSuccess) {
      events_[slot] = nullptr;
      return Go::kFailed;
    }
    if (hipEventRecord(events_[slot], stream) != hipSuccess)
      return Go::kFailed;
    if (layer < 2 * kGroup)
      return Go::kOn;
    hipError_t status;
    while ((status = hipEventQuery(events_[1 - slot])) == hipErrorNotReady) {
      if (check_())
        return Go::kCancelled;
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    return status == hipSuccess ? Go::kOn : Go::kFailed;
  }

private:
  static constexpr std::uint32_t kGroup = 4;
  std::function<bool()> check_;
  std::array<hipEvent_t, 2> events_{};
};

}  // namespace superroc::hip

#endif  // SUPERROC_CORE_HIP_PASS_PACER_HPP_
