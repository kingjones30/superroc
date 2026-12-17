#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "src/core/hip/snapshot_transfer.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/snapshot_copy.hpp"

namespace superroc::models::qwen38_flash_next::rocm {
namespace {
__global__ void CopyAlignedSnapshot(unsigned char* destination,
                                    const unsigned char* source,
                                    std::size_t bytes) {
  const auto thread = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const auto stride = std::size_t{gridDim.x} * blockDim.x;
  for (auto i = thread; i < bytes / sizeof(uint4); i += stride)
    reinterpret_cast<uint4*>(destination)[i] =
        reinterpret_cast<const uint4*>(source)[i];
  for (auto i = bytes / sizeof(uint4) * sizeof(uint4) + thread; i < bytes;
       i += stride)
    destination[i] = source[i];
}
bool Aligned(const void* pointer) {
  return (reinterpret_cast<std::uintptr_t>(pointer) & 15) == 0;
}
__global__ void CopyAlignedSnapshotGather(const superroc::hip::CopyDesc* descs,
                                          std::uint32_t count) {
  const auto thread = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const auto stride = std::size_t{gridDim.x} * blockDim.x;
  for (std::uint32_t desc = 0; desc < count; ++desc) {
    auto* destination = reinterpret_cast<uint4*>(descs[desc].destination);
    auto* source = reinterpret_cast<const uint4*>(descs[desc].source);
    for (auto i = thread; i < descs[desc].words; i += stride)
      destination[i] = source[i];
  }
}
hipError_t LaunchGather(const superroc::hip::CopyDesc* descs,
                        std::uint32_t count, hipStream_t stream) {
  if (!count) return hipSuccess;
  void* mapped = nullptr;
  const auto alias = hipHostGetDevicePointer(
      &mapped, const_cast<superroc::hip::CopyDesc*>(descs), 0);
  if (alias != hipSuccess) return alias;
  std::size_t bytes = 0;
  for (std::uint32_t i = 0; i < count; ++i)
    bytes += std::size_t{descs[i].words} << 4;
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>(160, bytes ? (bytes - 1) / 4096 + 1 : 1));
  hipLaunchKernelGGL(CopyAlignedSnapshotGather, dim3(blocks), dim3(256), 0,
                     stream, static_cast<const superroc::hip::CopyDesc*>(mapped),
                     count);
  return hipGetLastError();
}
struct RegisterGather {
  RegisterGather() { superroc::hip::SetGatherLauncher(LaunchGather); }
} const kRegisterGather;
void NoteSnapshotCopy(std::size_t bytes, bool download, int alias_status,
                      const char* path, const void* destination,
                      const void* source) {
  static const bool enabled = [] {
    const char* value = std::getenv("SUPERROC_CACHE_COPYLOG");
    return value != nullptr && value[0] == '1' && value[1] == '\0';
  }();
  if (!enabled || bytes < (std::size_t{1} << 20))
    return;
  static std::atomic<int> logged{0};
  if (logged.fetch_add(1, std::memory_order_relaxed) >= 200)
    return;
  std::fprintf(stderr,
               "SNAPCOPY bytes=%zu download=%d alias_status=%d path=%s "
               "dst_aligned=%d src_aligned=%d\n",
               bytes, download ? 1 : 0, alias_status, path,
               Aligned(destination) ? 1 : 0, Aligned(source) ? 1 : 0);
  std::fflush(stderr);
}
hipError_t CopySnapshot(void* destination, const void* source,
                        std::size_t bytes, hipStream_t stream, bool download) {
  if (download &&
      superroc::hip::GatherCopy(stream, destination, source, bytes))
    return hipSuccess;
  int alias_status = -1;
  if (bytes >= 4096 && destination && source && Aligned(destination) &&
      Aligned(source)) {
    void* mapped{};
    const auto status = hipHostGetDevicePointer(
        &mapped, download ? destination : const_cast<void*>(source), 0);
    alias_status = static_cast<int>(status);
    if (status == hipSuccess && mapped && Aligned(mapped)) {
      const auto blocks = static_cast<unsigned>(
          std::min<std::size_t>(160, (bytes - 1) / 4096 + 1));
      hipLaunchKernelGGL(
          CopyAlignedSnapshot, dim3(blocks), dim3(256), 0, stream,
          static_cast<unsigned char*>(download ? mapped : destination),
          static_cast<const unsigned char*>(download ? source : mapped), bytes);
      const auto launched = hipGetLastError();
      NoteSnapshotCopy(bytes, download, alias_status, "kernel", destination,
                       source);
      return launched;
    }
    if (status != hipSuccess) {
      if (status != hipErrorInvalidValue) {
        NoteSnapshotCopy(bytes, download, alias_status, "memcpy", destination,
                         source);
        return status;
      }
      // Ordinary host vectors are not registered; preserve their established
      // HIP behavior without leaving the rejected alias query sticky.
      (void)hipGetLastError();
    }
  }
  const auto copied =
      hipMemcpyAsync(destination, source, bytes,
                     download ? hipMemcpyDeviceToHost : hipMemcpyDefault,
                     stream);
  NoteSnapshotCopy(bytes, download, alias_status, "memcpy", destination,
                   source);
  return copied;
}
}  // namespace

hipError_t CopySnapshotToHost(void* destination, const void* source,
                              std::size_t bytes, hipStream_t stream) {
  return CopySnapshot(destination, source, bytes, stream, true);
}

hipError_t CopySnapshotToDevice(void* destination, const void* source,
                                std::size_t bytes, hipStream_t stream) {
  return CopySnapshot(destination, source, bytes, stream, false);
}

}  // namespace superroc::models::qwen38_flash_next::rocm
