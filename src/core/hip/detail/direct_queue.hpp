#ifndef SUPERROC_CORE_HIP_DETAIL_DIRECT_QUEUE_HPP_
#define SUPERROC_CORE_HIP_DETAIL_DIRECT_QUEUE_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "src/core/hip/launch_schedule.hpp"

namespace superroc::hip::detail {

/// One kernel argument from the code object's metadata.
struct Argument {
  std::uint32_t offset{0};
  std::uint32_t size{0};
  std::string kind;
  bool reads{true};   ///< false: the compiler proved it only writes
  bool writes{true};  ///< false: the compiler proved it only reads
};

/// A kernel as a dispatch packet and as a command list need it.
struct Kernel {
  std::string symbol;
  std::uint64_t object{0};
  std::uint32_t kernarg{0};
  std::uint32_t group{0};
  std::uint32_t scratch{0};
  std::vector<Argument> arguments;
  // State a command list needs beyond the packet fields.
  std::uint64_t entry{0};
  std::uint32_t rsrc1{0};
  std::uint32_t rsrc2{0};
  std::uint32_t rsrc3{0};
  std::uint32_t kd_private{0};
  std::uint16_t props{0};
  std::uint16_t preload{0};
  bool image_ok{false};
  bool described{false};
};

/// One launch before it becomes a packet.
struct Command {
  const Kernel* kernel{nullptr};
  dim3 blocks;
  dim3 block;
  std::uint32_t shared{0};
  std::vector<std::uint8_t> arguments;  ///< the kernel argument segment
  bool overlap{false};
  LaunchNeeds needs;  ///< one region per allocation it touches
};

/// The HIP calls of this process go to AMD's HRX runtime. It has no HSA
/// queues; there a pass runs as a graph with its real dependencies.
[[nodiscard]] bool OnHrx();

/// Why the own GPU queue cannot be used, empty when it can.
[[nodiscard]] bool QueueAvailable(std::string* why);
[[nodiscard]] bool QueueBroken();
/// Reports the queue as failed the way the queue callback does.
void FailQueue(const std::string& reason);
[[nodiscard]] std::uint64_t QueueReadIndex();

/// Copies the kernel named `symbol` (with its ".kd" suffix) into `out`.
[[nodiscard]] bool CopyKernel(const std::string& symbol, Kernel* out,
                              std::string* why);
/// The ".kd" symbol for a kernel function, empty when it has no name.
[[nodiscard]] std::string KernelSymbol(const void* function,
                                       hipStream_t stream);
/// The small copy kernel of the captured path, loaded on first use.
[[nodiscard]] bool FindCopyKernel(Kernel* out, hipStream_t stream,
                                  std::string* why);

/// Fills a command's argument segment from HIP's array of parameter
/// pointers and the values HIP adds itself.
[[nodiscard]] bool FillArguments(Command* command, void* const* parameters,
                                 std::string* why);
/// The same fill, straight into `dst` (`kernel.kernarg` bytes, zeroed
/// first), so a launch needs no segment of its own.
[[nodiscard]] bool WriteArguments(const Kernel& kernel, dim3 blocks, dim3 block,
                                  std::uint32_t shared, void* const* parameters,
                                  std::uint8_t* dst, std::string* why);

/// Command-list layout (legacy compute map; no other registers written).
inline constexpr std::uint32_t kOpSetShReg = 0x76;
inline constexpr std::uint32_t kOpDispatch = 0x15;
inline constexpr std::uint32_t kOpEventWrite = 0x46;
inline constexpr std::uint32_t kOpAcquireMem = 0x58;
inline constexpr std::uint32_t kOpIndirect = 0x3f;
inline constexpr std::uint32_t kRegNumThreadX = 0x207;
inline constexpr std::uint32_t kRegPgmLo = 0x20c;
inline constexpr std::uint32_t kRegPgmRsrc1 = 0x212;
inline constexpr std::uint32_t kRegLimits = 0x215;
inline constexpr std::uint32_t kRegPgmRsrc3 = 0x228;
inline constexpr std::uint32_t kRegUserData0 = 0x240;
inline constexpr std::uint32_t kMaxListDwords = 0x000fffff;

inline std::uint32_t ListPacket3(std::uint32_t op, std::uint32_t body,
                                 bool compute) {
  return (3u << 30) | ((body - 1) << 16) | (op << 8) |
         (compute ? (1u << 1) : 0u);
}

/// Writes register runs, skipping values this list already holds.
struct ListWriter {
  std::map<std::uint32_t, std::uint32_t> seen;
  std::vector<std::uint32_t> words;
  void Regs(std::uint32_t first, const std::uint32_t* values,
            std::size_t count) {
    std::size_t i = 0;
    while (i < count) {
      const auto same = [&](std::size_t at) {
        const auto it = seen.find(first + static_cast<std::uint32_t>(at));
        return it != seen.end() && it->second == values[at];
      };
      if (same(i)) {
        ++i;
        continue;
      }
      const std::size_t run = i;
      while (i < count && !same(i)) {
        seen[first + static_cast<std::uint32_t>(i)] = values[i];
        ++i;
      }
      words.push_back(ListPacket3(
          kOpSetShReg, 1 + static_cast<std::uint32_t>(i - run), true));
      words.push_back(first + static_cast<std::uint32_t>(run));
      words.insert(words.end(), values + run, values + i);
    }
  }
  void Dispatch(const Command& command, bool wave32) {
    words.push_back(ListPacket3(kOpDispatch, 4, true));
    words.push_back(command.blocks.x);
    words.push_back(command.blocks.y);
    words.push_back(command.blocks.z);
    words.push_back(0x0du | (wave32 ? (1u << 15) : 0u));
  }
  // Earlier waves finish, then shader L0/L1 forget; L2 is kept.
  void WaitCache() {
    words.push_back(ListPacket3(kOpEventWrite, 1, false));
    words.push_back(0x407);
    const std::uint32_t body[7] = {0, 0xffffffffu, 0x00ffffffu, 0,
                                   0, 10u,         0x00380u};
    words.push_back(ListPacket3(kOpAcquireMem, 7, false));
    words.insert(words.end(), body, body + 7);
  }
  void WaitFlush() {
    words.push_back(ListPacket3(kOpEventWrite, 1, false));
    words.push_back(0x407);
  }
  void AcquireSystem() {
    const std::uint32_t body[7] = {0,
                                   0xffffffffu,
                                   0xffu,
                                   0,
                                   0,
                                   4u,
                                   (1u << 16) | (1u << 15) | (1u << 14) |
                                       (1u << 9) | (1u << 8) | (1u << 7) |
                                       (1u << 6) | (1u << 5) | (1u << 4) | 1u};
    words.push_back(ListPacket3(kOpAcquireMem, 7, false));
    words.insert(words.end(), body, body + 7);
  }
};

/// The list's register layout is proven on this GPU (gfx1151).
[[nodiscard]] bool ListProven();

/// Appends one launch to `writer`; false when a list cannot express it
/// (scratch, call stack, host calls and the like).
[[nodiscard]] bool Listable(const Command& command, std::uint64_t kernarg,
                            ListWriter* writer);

/// Kernel-argument pool memory; `flags` is an HSA pool flag word.
[[nodiscard]] void* PoolAlloc(std::size_t bytes, std::uint32_t flags);
void PoolFree(void* memory);

/// A completion signal for a submitted list piece.
struct Signal {
  std::uint64_t handle{0};
};
[[nodiscard]] Signal CreateSignal();
void DestroySignal(Signal signal);
void ResetSignal(Signal signal);
/// Waits for the signal; 2 seconds without progress on the queue read
/// index reports the queue as failed and returns false. Never hangs.
[[nodiscard]] bool WaitSignal(Signal signal, std::string* error);

/// Builds the one vendor packet that starts the list at `list`
/// (`dwords` long). `completion` is null or a signal handle.
void BuildVendorPacket(const void* list, std::size_t dwords,
                       std::uint64_t completion, std::uint8_t packet[64],
                       std::uint32_t* full_header);
[[nodiscard]] bool SubmitVendor(const std::uint8_t packet[64],
                                std::uint32_t full_header, std::string* error);
[[nodiscard]] bool SubmitPackets(const hsa_kernel_dispatch_packet_t* packets,
                                 std::size_t count, std::string* error);
/// The dispatch packet header the captured path builds.
[[nodiscard]] std::uint32_t DispatchHeader(bool barrier, int acquire,
                                           int release);

/// DirectOverlap() also leaves a note for an open step on this thread;
/// the next listed launch takes it and gets no wait before it.
void NoteStepOverlap();
[[nodiscard]] bool TakeStepOverlap();

}  // namespace superroc::hip::detail
#endif  // ENGINE_ENABLE_HIP

#endif  // SUPERROC_CORE_HIP_DETAIL_DIRECT_QUEUE_HPP_
