// What the user asked for, and what every model asks before it uses the NPU.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "src/npu/platform_gate.hpp"

namespace superroc::npu {

struct NpuRequest {
  std::string programs;  // the directory with the NPU's programs
  PlatformFacts facts;
  std::size_t keep_free = 0;  // bytes of memory that the NPU leaves free
};

/// Nothing, with the reason in `why`, when the NPU stays off; the reason is
/// "off" when nobody asked for it. Loads no library and opens nothing: on a
/// machine where the NPU and the GPU may not work together, nothing may touch
/// the NPU. A library that this process was told to use instead
/// (SUPERROC_NPU_PLUGIN) is asked by the runtime whether it opens a device.
std::optional<NpuRequest> ReadNpuRequest(std::string* why);

/// Whether the test variable `name` is 1. For a family whose NPU path exists
/// but is not offered (docs/NPU.md): there `--npu` alone leaves the NPU closed.
bool UnofferedPathRequested(const char* name);

/// A whole number between `low` and `high`, `fallback` when the variable is not
/// set, 0 when its text is something else.
std::uint32_t NumberFromEnv(const char* name, std::uint32_t fallback,
                            std::uint32_t low, std::uint32_t high);

/// Bytes of memory that programs can still get.
std::size_t AvailableMemory();

/// "9.4 GiB"
std::string Gib(std::size_t bytes);

}  // namespace superroc::npu
