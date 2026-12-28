#ifndef SUPERROC_CORE_HIP_DIRECT_STEP_HPP_
#define SUPERROC_CORE_HIP_DIRECT_STEP_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace superroc::hip {

/// One reply step whose launches go to the own GPU queue as one command
/// list instead of the HIP stream. One per thread, not nested: an inner
/// one does nothing. Active only with SUPERROC_DIRECT_STEP=1 (default
/// off), when the stream is not being captured and the queue exists.
/// While it is alive, this program's hipLaunchKernel and the stream
/// calls named in direct_step.hip route through it.
class DirectStep {
public:
  explicit DirectStep(hipStream_t stream);
  ~DirectStep();
  DirectStep(const DirectStep&) = delete;
  DirectStep& operator=(const DirectStep&) = delete;

private:
  void* state_;  ///< StepState in direct_step.hip, null when inactive
};

/// Flushes an open step on this thread and waits; the stream then counts
/// as used. For library calls that launch on the step's stream without
/// passing through the replaced HIP calls.
void DirectStepYield();

}  // namespace superroc::hip
#endif  // ENGINE_ENABLE_HIP

#endif  // SUPERROC_CORE_HIP_DIRECT_STEP_HPP_
