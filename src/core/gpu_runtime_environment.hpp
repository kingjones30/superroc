// Defaults for the GPU runtime's own environment switches, set before the
// runtime starts.
//
// On an integrated Radeon the runtime registers ordinary process memory with
// the GPU driver in two places: its own host buffers (anonymous memory, by
// default), and any buffer over 1 MiB that is copied to or from the device
// (in 32 MiB windows). When the kernel later moves or unmaps a page in such a
// range (memory compaction, swap, a free), two things can go wrong:
//
// - The driver stops every GPU queue of the process until the range is mapped
//   again. A load or a first request then pauses with no GPU kernel running:
//   up to 0.9 s per load and 0.5 s on a first request were measured on a
//   Radeon 8060S with the page cache full.
// - Linux before the fix "drm/amdkfd: wait for the queue quiesce in concurrent
//   SVM evictions" (November 2026) waits for the queues only once when two
//   ranges lose pages at the same time. A copy that still runs then writes to,
//   or reads from, a page that has a new owner: whole pages of a saved
//   conversation stayed zero, and nothing reported it.
//
// HSA_USERPTR_FOR_PAGED_MEM=0 makes the runtime take its host buffers from
// the driver, which the kernel does not move. A GPU_PINNED_MIN_XFER_SIZE (in
// MiB) no copy reaches makes it copy large buffers through its staging
// buffer and register nothing.
//
// HSA_USE_SVM=0 does the same for the save areas of the compute queues; the
// engine sets it only for a model that needs no managed memory
// (driver_memory.hpp says when).
//
// The engine calls ApplyGpuRuntimeDefaults first in main. Test and tool
// programs get the same values before their main, from
// gpu_runtime_defaults_object.cpp (cmake/GpuRuntimeDefaults.cmake), so they
// copy the way the engine does.
#ifndef SUPERROC_CORE_GPU_RUNTIME_ENVIRONMENT_HPP_
#define SUPERROC_CORE_GPU_RUNTIME_ENVIRONMENT_HPP_

#include <cstdlib>
#include <cstring>

namespace superroc::core {

inline constexpr const char* kRuntimeHostBuffersKey =
    "HSA_USERPTR_FOR_PAGED_MEM";
inline constexpr const char* kRuntimeHostBuffersFromDriver = "0";
inline constexpr const char* kRuntimePinnedCopyKey = "GPU_PINNED_MIN_XFER_SIZE";
// 1 TiB, in MiB.
inline constexpr const char* kRuntimePinnedCopyNever = "1048576";

inline constexpr const char* kRuntimeSharedMemoryKey = "HSA_USE_SVM";
inline constexpr const char* kRuntimeSharedMemoryOff = "0";

// A program that applies the defaults has this section;
// tests/tools/gpu_runtime_defaults_check.py looks for it.
#if defined(__ELF__)
__attribute__((section("superroc_gpu_defaults")))
#endif
inline constexpr char kGpuRuntimeDefaultsMark[] = "applied";

// Call before the first GPU runtime call. A value already in the environment
// is kept, so either switch can be set back from outside
// (HSA_USERPTR_FOR_PAGED_MEM=1, GPU_PINNED_MIN_XFER_SIZE=1).
inline void ApplyGpuRuntimeDefaults() {
#if defined(__ELF__)
  // Keeps the mark, and with it its section, in every program that calls this.
  __asm__ volatile("" : : "r"(&kGpuRuntimeDefaultsMark));
#endif
  (void)::setenv(kRuntimeHostBuffersKey, kRuntimeHostBuffersFromDriver, 0);
  (void)::setenv(kRuntimePinnedCopyKey, kRuntimePinnedCopyNever, 0);
}

// Call before the first GPU runtime call, only when no managed memory will be
// asked for. A value already in the environment is kept.
inline void TakeQueueSaveAreasFromDriver() {
  (void)::setenv(kRuntimeSharedMemoryKey, kRuntimeSharedMemoryOff, 0);
}

[[nodiscard]] inline bool QueueSaveAreasComeFromDriver() {
  const char* const value = std::getenv(kRuntimeSharedMemoryKey);
  return value != nullptr && std::strcmp(value, kRuntimeSharedMemoryOff) == 0;
}

}  // namespace superroc::core
#endif
