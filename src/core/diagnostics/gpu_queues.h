#ifndef SUPERROC_CORE_DIAGNOSTICS_GPU_QUEUES_H_
#define SUPERROC_CORE_DIAGNOSTICS_GPU_QUEUES_H_

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace superroc::diagnostics {

/// Hardware compute queues the gfx1151 command processor keeps mapped without
/// time-slicing. Past this total, counted across every process on the device,
/// the firmware scheduler cycles the queues even when all of them are empty:
/// the GPU then reports a busy engine at its top shader clock and draws about
/// 26 W above idle until one of the processes exits.
inline constexpr std::uint32_t kComputeQueueBudget = 8;

/// Compute queues any process holds once it dispatches at all. The first
/// dispatch claims two regardless of GPU_MAX_HW_QUEUES, so a device fits four
/// HIP processes at most, however modest each one is.
inline constexpr std::uint32_t kMinimumProcessQueues = 2;

/// Queues the HIP runtime pools by default. Used only to decide whether an
/// unmeasured modality has room to keep the runtime's own default.
inline constexpr std::uint32_t kRuntimeDefaultCap = 4;

/// Compute and SDMA queues open across every process on the device.
struct QueueCensus {
  std::uint32_t compute_queues{0};
  std::uint32_t sdma_queues{0};
  std::uint32_t processes{0};
};

/// Counts the queues every process on the device currently holds, including
/// processes this one does not own: the KFD nodes are world-readable, so a
/// llama.cpp server or a stray benchmark is visible here too. Reads no HIP
/// state and is safe to call before the runtime initialises.
[[nodiscard]] QueueCensus QueryQueueCensus(
    const std::filesystem::path& sys_root = "/sys");

/// Server modality, which decides how many hardware queues to ask for.
enum class QueueProfile : std::uint8_t {
  /// serve llm: measured flat from the runtime default down to a single queue,
  /// at one and at four concurrent requests.
  kText,
  /// serve tts and serve asr: stages run in sequence and each ends in a stream
  /// synchronise, so extra queues have no independent work to overlap.
  kAudio,
  /// serve image and serve video: never measured, so the runtime default
  /// stands unless the budget is too tight to hold it.
  kUnmeasured,
};

struct QueuePlan {
  /// Compute queues already held when this process started.
  std::uint32_t observed_queues{0};
  /// GPU_MAX_HW_QUEUES to request. Zero leaves the variable untouched.
  std::uint32_t cap{0};
  /// Upper bound on the queues this process will add. A process that creates
  /// fewer streams than its cap allows settles below this.
  std::uint32_t expected_queues{0};
  /// The operator set GPU_MAX_HW_QUEUES; their value is never overridden.
  bool operator_supplied{false};
  /// The operator's value, when it parses as a queue count. Zero means it does
  /// not, and only the floor can be reasoned about.
  std::uint32_t operator_cap{0};
  /// Even the two-queue floor does not fit: the device will idle busy.
  bool exceeds_budget{false};
  /// The upper bound does not fit, so the device may idle busy. Always set
  /// when exceeds_budget is. For a cap this process chose the two agree, since
  /// it only ever picks a cap that fits; they differ for an operator value,
  /// which is honoured whether or not it fits.
  bool may_exceed_budget{false};
};

/// Chooses a cap for this modality, clamped down to what the device has left.
/// The cap is only ever lowered to fit, never raised to fill free slots, so a
/// server's throughput does not depend on the order the servers were started.
[[nodiscard]] QueuePlan PlanQueues(QueueProfile profile,
                                   const QueueCensus& census,
                                   const char* operator_value);

/// Exports GPU_MAX_HW_QUEUES for a plan that asks for a cap. Must run before
/// the process makes its first HIP dispatch: the runtime reads the variable
/// once, grows its queue pool to the cap, and then releases nothing for the
/// lifetime of the process - neither hipStreamDestroy nor hipDeviceReset gives
/// a hardware queue back.
void ApplyQueuePlan(const QueuePlan& plan);

/// Renders the plan as a log line for the queue-budget event.
[[nodiscard]] std::string DescribeQueuePlan(std::string_view kind,
                                            const QueuePlan& plan);

/// Renders the warning shown when the device is already at its budget.
[[nodiscard]] std::string DescribeQueuePressure(const QueuePlan& plan);

/// Host bytes the GPU runtime registers for each compute queue it opens: the
/// queue's wave context save area plus its debugger area. The driver lets the
/// kernel move these pages unless they are pinned, and each move pauses every
/// queue of the process, so pinning them is what the locked-memory limit pays
/// for. Read from the first GPU node of the KFD topology (`cwsr_size`, plus 32
/// bytes per wave slot rounded up to a page); the gfx1151 value, 19,226,624
/// bytes (about 18.3 MiB), when the topology cannot be read.
[[nodiscard]] std::uint64_t QueueSaveAreaBytes(
    const std::filesystem::path& sys_root = "/sys");

/// Locked memory the server asks for: one save area per expected queue plus a
/// margin for the runtime's smaller registrations. Three queues (a text
/// model) need 66,068,480 bytes of the 67,108,864 in a 64 MiB limit.
[[nodiscard]] std::uint64_t MemlockNeedBytes(std::uint32_t queues,
                                             std::uint64_t save_area_bytes);

/// Outcome of raising the soft RLIMIT_MEMLOCK. Byte values use UINT64_MAX for
/// "unlimited".
struct MemlockRaise {
  std::uint64_t before{0};
  std::uint64_t after{0};
  std::uint64_t hard{0};
  std::uint64_t needed{0};
  /// The soft limit was changed.
  bool raised{false};
  /// The hard limit is below the need, so the soft limit stops short of it.
  bool capped{false};
  /// getrlimit or setrlimit failed; nothing was changed.
  bool failed{false};
};

/// Raises the soft RLIMIT_MEMLOCK to min(hard limit, `needed`). Needs no
/// privilege: a process may move its soft limit anywhere up to its hard limit.
/// Never lowers the soft limit and never touches the hard limit.
[[nodiscard]] MemlockRaise RaiseMemlockSoftLimit(std::uint64_t needed);

/// Renders the raise as a log line with the limit before and after.
[[nodiscard]] std::string DescribeMemlockRaise(const MemlockRaise& raise,
                                               std::uint32_t queues);

}  // namespace superroc::diagnostics

#endif  // SUPERROC_CORE_DIAGNOSTICS_GPU_QUEUES_H_
