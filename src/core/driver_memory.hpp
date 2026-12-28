// Whether a model's files fit into the memory the GPU driver hands out, asked
// before the GPU runtime starts.
//
// The runtime keeps one save area per compute queue (about 18 MiB each) in
// ordinary process memory that it registers with the driver through the
// driver's shared-memory (SVM) interface. When the kernel moves a page of it,
// the driver stops every GPU queue of the process until the area is mapped
// again. Pins prevent that, but need a locked-memory limit that many systems
// set too low (8 MiB). HSA_USE_SVM=0 makes the runtime take these areas from
// the driver instead, whose memory the kernel does not move.
//
// The price: managed memory, where weights go that do not fit into the
// driver's share of the RAM (half of it unless ttm.pages_limit says more),
// needs that interface. So it is given up only where the files leave room.
#ifndef SUPERROC_CORE_DRIVER_MEMORY_HPP_
#define SUPERROC_CORE_DRIVER_MEMORY_HPP_

#include <cstdint>
#include <span>
#include <string>

namespace superroc::core {

/// Kept free beside the files: 32 GiB of saved chats, the most a server takes
/// by itself, and 8 GiB for its context and scratch memory.
inline constexpr std::uint64_t kDriverMemoryReserve = 40ULL << 30;

/// Bytes of every model file that the arguments name, as PATH or --flag=PATH.
/// A file of a split set (NAME-00001-of-00004.gguf) counts with all of its
/// parts, each file once. Zero when no argument names a model file.
[[nodiscard]] std::uint64_t ModelFileBytes(std::span<const char* const> args);

/// The most memory the driver hands out on this machine, from the kernel's
/// ttm.pages_limit. Zero when it cannot be read.
[[nodiscard]] std::uint64_t DriverMemoryLimit(
    const std::string& path = "/sys/module/ttm/parameters/pages_limit");

/// True when the files are known and fit with the reserve.
[[nodiscard]] constexpr bool FitsDriverMemory(std::uint64_t file_bytes,
                                              std::uint64_t limit) noexcept {
  return file_bytes != 0 && limit > kDriverMemoryReserve &&
         file_bytes <= limit - kDriverMemoryReserve;
}

}  // namespace superroc::core

#endif  // SUPERROC_CORE_DRIVER_MEMORY_HPP_
