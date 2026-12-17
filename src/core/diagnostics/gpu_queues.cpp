#include "src/core/diagnostics/gpu_queues.h"

#include <sys/resource.h>

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace superroc::diagnostics {
namespace {

constexpr const char* kQueueCapEnvironment = "GPU_MAX_HW_QUEUES";

/// gfx1151: cwsr_size 19,185,664 + 80 SIMDs x 16 waves x 32 bytes.
constexpr std::uint64_t kFallbackSaveAreaBytes = 19'226'624;
/// Room for the runtime's smaller registrations beside the save areas.
constexpr std::uint64_t kMemlockMarginBytes = 8ULL << 20;

/// Reads `key value` from a KFD node's properties file. Zero when absent.
std::uint64_t NodeProperty(const std::string& properties,
                           std::string_view key) {
  std::size_t pos = 0;
  while (pos < properties.size()) {
    std::size_t end = properties.find('\n', pos);
    if (end == std::string::npos) {
      end = properties.size();
    }
    const std::string_view line(properties.data() + pos, end - pos);
    pos = end + 1;
    if (line.size() > key.size() && line.starts_with(key) &&
        line[key.size()] == ' ') {
      std::uint64_t value = 0;
      const char* first = line.data() + key.size() + 1;
      const auto result = std::from_chars(first, line.data() + line.size(),
                                          value);
      return result.ec == std::errc{} ? value : 0;
    }
  }
  return 0;
}

std::uint64_t LimitBytes(rlim_t value) {
  return value == RLIM_INFINITY ? UINT64_MAX
                                : static_cast<std::uint64_t>(value);
}

std::string BytesText(std::uint64_t value) {
  return value == UINT64_MAX ? std::string("unlimited") : std::to_string(value);
}

/// KFD writes a bare "0" or "1" with no trailing newline, so the file is read
/// whole and trimmed rather than parsed a line at a time.
std::string ReadTrimmed(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return {};
  }
  std::string value((std::istreambuf_iterator<char>(file)),
                    std::istreambuf_iterator<char>());
  while (!value.empty() && (value.back() == '\n' || value.back() == '\r' ||
                            value.back() == ' ')) {
    value.pop_back();
  }
  return value;
}

std::uint32_t PreferredCap(QueueProfile profile) {
  switch (profile) {
    case QueueProfile::kText:
      return 2;
    case QueueProfile::kAudio:
      return 1;
    case QueueProfile::kUnmeasured:
      return 0;
  }
  return 0;
}

}  // namespace

std::uint64_t QueueSaveAreaBytes(const std::filesystem::path& sys_root) {
  const auto nodes = sys_root / "class" / "kfd" / "kfd" / "topology" / "nodes";
  std::error_code error;
  if (!std::filesystem::is_directory(nodes, error)) {
    return kFallbackSaveAreaBytes;
  }
  std::vector<std::filesystem::path> paths;
  for (const auto& node : std::filesystem::directory_iterator(
           nodes, std::filesystem::directory_options::skip_permission_denied,
           error)) {
    paths.push_back(node.path());
  }
  // Node numbers order the devices; CPU nodes report a zero save area.
  std::sort(paths.begin(), paths.end());
  for (const auto& node : paths) {
    const std::string properties = ReadTrimmed(node / "properties");
    const std::uint64_t cwsr = NodeProperty(properties, "cwsr_size");
    if (cwsr == 0) {
      continue;
    }
    constexpr std::uint64_t kPage = 4096;
    const std::uint64_t debug = NodeProperty(properties, "simd_count") *
                                NodeProperty(properties, "max_waves_per_simd") *
                                32;
    return cwsr + (debug + kPage - 1) / kPage * kPage;
  }
  return kFallbackSaveAreaBytes;
}

std::uint64_t MemlockNeedBytes(std::uint32_t queues,
                               std::uint64_t save_area_bytes) {
  return std::uint64_t{queues} * save_area_bytes + kMemlockMarginBytes;
}

MemlockRaise RaiseMemlockSoftLimit(std::uint64_t needed) {
  MemlockRaise raise;
  raise.needed = needed;
  rlimit limit{};
  if (::getrlimit(RLIMIT_MEMLOCK, &limit) != 0) {
    raise.failed = true;
    return raise;
  }
  raise.before = LimitBytes(limit.rlim_cur);
  raise.hard = LimitBytes(limit.rlim_max);
  raise.after = raise.before;
  raise.capped = raise.hard < needed;
  const std::uint64_t target = std::min(raise.hard, needed);
  if (raise.before >= target) {
    return raise;
  }
  rlimit wanted = limit;
  wanted.rlim_cur = static_cast<rlim_t>(target);
  if (::setrlimit(RLIMIT_MEMLOCK, &wanted) != 0) {
    raise.failed = true;
    return raise;
  }
  raise.after = target;
  raise.raised = true;
  return raise;
}

std::string DescribeMemlockRaise(const MemlockRaise& raise,
                                 std::uint32_t queues) {
  std::string message = "event=memlock action=";
  message += raise.failed   ? "failed"
             : raise.raised ? "raised"
                            : "kept";
  message += " before_bytes=" + BytesText(raise.before);
  message += " after_bytes=" + BytesText(raise.after);
  message += " hard_bytes=" + BytesText(raise.hard);
  message += " needed_bytes=" + BytesText(raise.needed);
  message += " queues=" + std::to_string(queues);
  if (raise.capped && raise.after < raise.needed) {
    message +=
        " detail=the hard limit is below the need; GPU queue save areas "
        "(about 18.3 MiB each) stay unpinned and the GPU pauses when the "
        "kernel moves them. Raise LimitMEMLOCK (96 MiB covers four "
        "queues: a model with a vision projector or a drafter)";
  }
  return message;
}

QueueCensus QueryQueueCensus(const std::filesystem::path& sys_root) {
  QueueCensus census;
  const auto root = sys_root / "class" / "kfd" / "kfd" / "proc";
  std::error_code error;
  if (!std::filesystem::is_directory(root, error)) {
    return census;
  }
  for (const auto& process : std::filesystem::directory_iterator(
           root, std::filesystem::directory_options::skip_permission_denied,
           error)) {
    const auto queues = process.path() / "queues";
    if (!std::filesystem::is_directory(queues, error)) {
      continue;
    }
    bool counted = false;
    for (const auto& queue : std::filesystem::directory_iterator(
             queues, std::filesystem::directory_options::skip_permission_denied,
             error)) {
      const auto type = ReadTrimmed(queue.path() / "type");
      if (type == "0") {
        ++census.compute_queues;
        counted = true;
      } else if (type == "1") {
        ++census.sdma_queues;
        counted = true;
      }
    }
    if (counted) {
      ++census.processes;
    }
  }
  return census;
}

QueuePlan PlanQueues(QueueProfile profile, const QueueCensus& census,
                     const char* operator_value) {
  QueuePlan plan;
  plan.observed_queues = census.compute_queues;

  if (operator_value != nullptr && *operator_value != '\0') {
    // A deliberate operator setting is never overridden, but it is still
    // checked: a cap of N resolves to at most N + 1 resident queues, which is
    // enough to tell the operator their choice will not fit.
    plan.operator_supplied = true;
    const std::string_view value(operator_value);
    std::uint32_t parsed = 0;
    const auto [end, error] =
        std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (error == std::errc{} && end == value.data() + value.size() &&
        parsed > 0) {
      plan.operator_cap = parsed;
      plan.expected_queues = parsed + 1;
    } else {
      // Unparseable: only the floor every process pays can be reasoned about.
      plan.expected_queues = kMinimumProcessQueues;
    }
    plan.exceeds_budget =
        census.compute_queues + kMinimumProcessQueues > kComputeQueueBudget;
    plan.may_exceed_budget =
        census.compute_queues + plan.expected_queues > kComputeQueueBudget;
    return plan;
  }

  const std::uint32_t room = kComputeQueueBudget > census.compute_queues
                                 ? kComputeQueueBudget - census.compute_queues
                                 : 0;
  // A cap of N resolves to at most N + 1 resident queues, so N + 1 has to fit.
  const std::uint32_t fits = room > kMinimumProcessQueues ? room - 1 : 1;
  const std::uint32_t preferred = PreferredCap(profile);

  if (preferred == 0) {
    if (room >= kRuntimeDefaultCap + 1) {
      // Room to spare and no measurement to justify a cap: leave the runtime
      // default alone.
      plan.expected_queues = kRuntimeDefaultCap + 1;
      return plan;
    }

    plan.cap = fits;
  } else {
    plan.cap = preferred < fits ? preferred : fits;
  }
  if (plan.cap < 1) {
    plan.cap = 1;
  }
  plan.expected_queues = plan.cap + 1;
  // The cap was chosen to fit, so it only fails when even the floor does not.
  plan.exceeds_budget =
      census.compute_queues + plan.expected_queues > kComputeQueueBudget;
  plan.may_exceed_budget = plan.exceeds_budget;
  return plan;
}

void ApplyQueuePlan(const QueuePlan& plan) {
  if (plan.cap == 0) {
    return;
  }
  // Never clobbers an existing value; the operator case returns a zero cap.
  (void)::setenv(kQueueCapEnvironment, std::to_string(plan.cap).c_str(), 0);
}

std::string DescribeQueuePlan(std::string_view kind, const QueuePlan& plan) {
  std::string message = "event=queue_budget kind=";
  message += kind;
  message += " observed=" + std::to_string(plan.observed_queues);
  message += " budget=" + std::to_string(kComputeQueueBudget);
  if (plan.operator_supplied && plan.operator_cap == 0) {
    // An unparseable value bounds nothing beyond the floor every process pays.
    message += " expected_max=unknown cap=operator";
  } else if (plan.operator_supplied) {
    message += " expected_max=" + std::to_string(plan.expected_queues);
    message += " cap=operator:" + std::to_string(plan.operator_cap);
  } else if (plan.cap == 0) {
    message += " expected_max=" + std::to_string(plan.expected_queues);
    message += " cap=runtime";
  } else {
    message += " expected_max=" + std::to_string(plan.expected_queues);
    message += " cap=" + std::to_string(plan.cap);
  }
  return message;
}

std::string DescribeQueuePressure(const QueuePlan& plan) {
  std::string message = "event=queue_budget_exceeded observed=";
  message += std::to_string(plan.observed_queues);
  message += " budget=" + std::to_string(kComputeQueueBudget);
  if (plan.exceeds_budget) {
    // Even the floor every process pays does not fit, so this is certain.
    message += " adds_at_least=" + std::to_string(kMinimumProcessQueues);
  } else {
    // The operator's cap is honoured whether or not it fits; the upper bound
    // is what says it will not.
    message += " adds_up_to=" + std::to_string(plan.expected_queues);
    message += " cap=operator:" + std::to_string(plan.operator_cap);
  }
  message +=
      " detail=the GPU reports a busy engine at its top clock while idle,"
      " about 26 W above idle, until a process holding queues exits";
  return message;
}

}  // namespace superroc::diagnostics
