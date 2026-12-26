#pragma once
// Fence between the verification tap buffer writer (the rows pass on the
// target stream) and its device readers (tap copies queued on the draft
// stream). When a round queues no draft call, nothing host-syncs the draft
// stream, so the next rows pass must wait on the stream instead: the last
// tap-buffer read records this event on the draft stream, and the next pass
// that writes the buffer waits for it on its own stream (no host wait).
#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>

namespace superroc::hip {

// Process-wide fence for the verification tap buffers. Each session has its
// own buffer and draft stream; a record waits for the one before it when that
// came from another stream, so the one event covers the reads of all.
inline hipEvent_t& DsparkTapFenceEvent() {
  static hipEvent_t event = nullptr;
  return event;
}

inline hipStream_t& DsparkTapFenceStream() {
  static hipStream_t stream = nullptr;
  return stream;
}

inline bool& DsparkTapFenceArmed() {
  static bool armed = false;
  return armed;
}

// Record after the last queued copy that reads the tap buffer. Runs on the
// caller's draft stream; returns false when the record itself fails.
[[nodiscard]] inline bool DsparkTapFenceRecord(hipStream_t draft_stream) {
  hipEvent_t& event = DsparkTapFenceEvent();
  if (event == nullptr) {
    if (::hipEventCreateWithFlags(&event, hipEventDisableTiming) !=
        ::hipSuccess) {
      event = nullptr;
      return false;
    }
  }
  if (DsparkTapFenceArmed() && DsparkTapFenceStream() != draft_stream &&
      ::hipStreamWaitEvent(draft_stream, event, 0) != ::hipSuccess) {
    return false;
  }
  if (::hipEventRecord(event, draft_stream) != ::hipSuccess) {
    return false;
  }
  DsparkTapFenceStream() = draft_stream;
  DsparkTapFenceArmed() = true;
  return true;
}

// Wait before a rows pass writes the tap buffer. No host wait: later work on
// target_stream orders behind the recorded tap reads. No-op until the first
// record, so the first pass never waits.
[[nodiscard]] inline bool DsparkTapFenceWait(hipStream_t target_stream) {
  if (!DsparkTapFenceArmed()) {
    return true;
  }
  const hipEvent_t event = DsparkTapFenceEvent();
  if (event == nullptr) {
    return true;
  }
  return ::hipStreamWaitEvent(target_stream, event, 0) == ::hipSuccess;
}

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)
