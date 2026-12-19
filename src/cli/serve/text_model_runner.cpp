#include "src/cli/serve/text_model_runner.hpp"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "src/cli/serve/component_text_cache.hpp"
#include "src/cli/serve/continuation_disk_store.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/core/cache_timeline.hpp"
#include "src/core/canonical.hpp"
#include "src/core/diagnostics/build_info.hpp"
#include "src/core/env.hpp"
#include "src/core/json.hpp"

namespace superroc::server {

std::optional<ChatRequest> ConstrainChatRequest(
    const ChatRequest& request, const TextModelRunner& runner,
    sampling::SamplingConfig* sampling,
    std::optional<sampling::JsonConstraint::ToolFormat>* tool_format) {
  // Output parsing needs the model's dialect even without tool constraints
  // (for example Qwen's whitespace boundary after </think>).
  const auto format = runner.ToolFormat();
  if (tool_format)
    *tool_format = format;
  if (format == sampling::JsonConstraint::ToolFormat::kCohere2Moe) {
    // North Mini Code: tool calls are JSON in an action block, parsed
    // after generation; no grammar constrains them. A response format
    // instructs through the prompt only, again with no grammar.
    if (!request.response_format)
      return std::nullopt;
    auto constrained = request;
    std::string instruction = request.response_format->prompt();
    if (!request.response_format_description.empty())
      instruction = request.response_format_description + "\n\n" + instruction;
    if (!constrained.messages.empty() &&
        (constrained.messages.front().role == tokenization::ChatRole::kSystem ||
         constrained.messages.front().role ==
             tokenization::ChatRole::kDeveloper)) {
      auto& front = constrained.messages.front();
      const std::size_t base = front.framing_suffix.size() + 2;
      front.framing_client_ranges.emplace_back(base, instruction.size());
      front.framing_suffix += "\n\n" + instruction;
    } else {
      tokenization::ChatMessage message{tokenization::ChatRole::kSystem, ""};
      message.framing_client_ranges.emplace_back(0, instruction.size());
      message.framing_suffix = std::move(instruction);
      constrained.messages.insert(constrained.messages.begin(),
                                  std::move(message));
    }
    return constrained;
  }
  if (runner.UnconstrainedNativeTools() && !request.response_format) {
    // Ling3 (Super Roc): Ling-3.0 has no constraint vocabulary. Its GLM-style
    // tool_call blocks (<arg_key>/<arg_value>) render in the model's own
    // template and are parsed after generation, as the Ling-VL build did; a
    // required call is checked by that parse (tool_choice_unsatisfied).
    // response_format still needs a vocabulary and is refused below.
    return std::nullopt;
  }
  if (runner.Lfm2PythonicTools() && !request.response_format) {
    // LFM2 (Super Roc): a required call (the render prefills
    // "<|tool_call_start|>") is constrained to "[", the offered names,
    // declared keys and Python literals. Auto/none stay
    // unconstrained and are parsed after generation.
    // SUPERROC_LFM2_TOOL_GRAMMAR=0 turns the grammar off.
    static const bool lfm2_grammar = [] {
      const char* env = ::superroc::core::GetEnv("SUPERROC_LFM2_TOOL_GRAMMAR");
      return env == nullptr || std::strcmp(env, "0") != 0;
    }();
    if (!lfm2_grammar || request.tools.empty() ||
        request.tool_choice != ChatRequest::ToolChoice::kRequired)
      return std::nullopt;
    std::vector<sampling::JsonConstraint::Lfm2Tool> tools;
    for (const auto& tool : request.tools)
      tools.push_back({tool.name, tool.parameters_json.empty()
                                      ? json::Value()
                                      : json::parse(tool.parameters_json)});
    sampling->constraint =
        runner.BindConstraint(sampling::JsonConstraint::Lfm2RequiredCall(
            tools, request.parallel_tool_calls));
    return request;
  }
  if (runner.InklingBlockParse() && !request.response_format) {
    // Inkling 2 (Super ROC): the <|message_model|> block stream has no
    // constraint vocabulary. Its calls are parsed after generation; a
    // required call is checked by that parse (tool_choice_unsatisfied).
    // response_format still needs a vocabulary and is refused below.
    return std::nullopt;
  }
  if (!request.response_format &&
      (request.tools.empty() ||
       request.tool_choice == ChatRequest::ToolChoice::kNone))
    return std::nullopt;
  auto constrained = request;
  auto instruction = request.response_format ? request.response_format->prompt()
                                             : std::string();
  // Byte ranges of `instruction` that come from the client: the schema text
  // and the response-format description. The rest (tool-call delimiters) is
  // server framing.
  std::vector<std::pair<std::size_t, std::size_t>> client_ranges;
  if (!instruction.empty())
    client_ranges.emplace_back(0, instruction.size());
  auto grammar = request.response_format;
  if (!runner
           .Lfm2PythonicTools()) {  // LFM2: no Qwen tool grammar; the pythonic
                                    // format is parsed after generation
    if (!request.tools.empty() &&
        request.tool_choice != ChatRequest::ToolChoice::kNone) {
      std::vector<sampling::JsonConstraint::Tool> tools;
      const bool required =
          request.tool_choice == ChatRequest::ToolChoice::kRequired;
      for (const auto& tool : request.tools) {
        const auto definition = tool.definition_json.empty()
                                    ? json::Value()
                                    : json::parse(tool.definition_json);
        const auto* function = definition.find("function");
        const auto* strict = function ? function->find("strict") : nullptr;
        const bool enforce = strict && strict->as_bool();
        auto schema = json::parse(tool.parameters_json);
        auto native =
            sampling::JsonConstraint::ToolParameters(schema, enforce, format);
        tools.emplace_back(tool.name, std::move(native));
      }
      grammar = sampling::JsonConstraint::WithTools(
          grammar, std::move(tools), required,
          !request.response_format && request.parallel_tool_calls, format);
      if (format == sampling::JsonConstraint::ToolFormat::kJson)
        instruction +=
            "\nIf a tool is needed, respond using the JSON tool-call form "
            "<tool_call>{\"name\":\"function_name\",\"arguments\":{...}}</"
            "tool_call>. "
            "Tool arguments must follow the chosen function's schema.";
      if (request.response_format)
        instruction += " The JSON response schema applies to the final answer.";
    }
  }  // LFM2: end skip of Qwen tool grammar
  if (!request.response_format_description.empty()) {
    const std::size_t shift = request.response_format_description.size() + 2;
    for (auto& range : client_ranges)
      range.first += shift;
    client_ranges.insert(client_ranges.begin(),
                         {0, request.response_format_description.size()});
    instruction.insert(0, request.response_format_description + "\n\n");
  }
  if (instruction.empty()) {
    // Native constraints follow the model's existing template. In particular
    // they do not change prompt tokens or invalidate continuation checkpoints.
  } else if (!constrained.messages.empty() &&
             (constrained.messages.front().role ==
                  tokenization::ChatRole::kSystem ||
              constrained.messages.front().role ==
                  tokenization::ChatRole::kDeveloper)) {
    auto& front = constrained.messages.front();
    const std::size_t base = front.framing_suffix.size() + 2;
    for (const auto& [offset, size] : client_ranges)
      front.framing_client_ranges.emplace_back(base + offset, size);
    front.framing_suffix += "\n\n" + instruction;
  } else {
    tokenization::ChatMessage message{tokenization::ChatRole::kSystem, ""};
    message.framing_suffix = std::move(instruction);
    message.framing_client_ranges = std::move(client_ranges);
    constrained.messages.insert(constrained.messages.begin(),
                                std::move(message));
  }
  const auto output_state = runner.InitialOutputState(request);
  if (output_state == TextGenerationBackend::InitialOutputState::kReasoning)
    grammar = sampling::JsonConstraint::WithReasoning(grammar);
  else if (output_state == TextGenerationBackend::InitialOutputState::kAuto &&
           (format == sampling::JsonConstraint::ToolFormat::kMiniCpm5 ||
            format == sampling::JsonConstraint::ToolFormat::kFlint))
    // Flint (RecursiveSI/flint) is not prefilled into a reasoning block; it
    // may open "<think>" itself before the answer or the call. MiniCPM5
    // uses this only if a caller left the state on auto: its served path
    // prefills <think> and starts in reasoning instead.
    grammar = sampling::JsonConstraint::WithOptionalReasoning(grammar);
  sampling->constraint = runner.BindConstraint(grammar);
  return constrained;
}

std::optional<std::string> LlamaRenderPrompt(
    const ChatRequest& request, std::vector<core::TextSpan>* spans) {
  if (!request.tools.empty() &&
      request.tool_choice != ChatRequest::ToolChoice::kNone) {
    return std::nullopt;
  }
  std::string concat;
  for (const auto& message : request.messages) {
    // SR-03: message.content and the client ranges of framing_suffix are
    // client text; the rest of the suffix is server framing.
    const auto begin = concat.size();
    concat += message.content;
    if (spans != nullptr && !message.content.empty()) {
      spans->push_back({begin, concat.size() - begin});
    }
    const auto suffix_begin = concat.size();
    concat += message.framing_suffix;
    if (spans != nullptr) {
      for (const auto& [offset, size] : message.framing_client_ranges) {
        if (size != 0 && offset + size <= message.framing_suffix.size())
          spans->push_back({suffix_begin + offset, size});
      }
    }
  }
  return concat;
}

std::optional<std::uint64_t> MeminfoAvailableBytes(std::string_view meminfo) {
  std::optional<std::uint64_t> available_kib;
  std::uint64_t cma_free_kib = 0;
  std::istringstream lines{std::string(meminfo)};
  for (std::string line; std::getline(lines, line);) {
    std::istringstream fields(line);
    std::string key;
    std::uint64_t kib = 0;
    if (!(fields >> key >> kib))
      continue;
    if (key == "MemAvailable:")
      available_kib = kib;
    else if (key == "CmaFree:")
      cma_free_kib = kib;
  }
  if (!available_kib)
    return std::nullopt;
  return (*available_kib > cma_free_kib ? *available_kib - cma_free_kib : 0) *
         1024;
}

std::optional<std::uint64_t> MeminfoTotalBytes(std::string_view meminfo) {
  std::istringstream lines{std::string(meminfo)};
  for (std::string line; std::getline(lines, line);) {
    std::istringstream fields(line);
    std::string key;
    std::uint64_t kib = 0;
    if ((fields >> key >> kib) && key == "MemTotal:")
      return kib * 1024;
  }
  return std::nullopt;
}

std::uint64_t CgroupAvailableBytes(const std::filesystem::path& root,
                                   std::string_view membership_text,
                                   std::uint64_t host_available) {
  std::uint64_t available = host_available;
  // A cgroup limit can be much smaller than the host's available memory.
  // Walk parents too: a child may say "max" beneath a limited ancestor.
  std::istringstream membership{std::string(membership_text)};
  for (std::string line; std::getline(membership, line);) {
    if (!line.starts_with("0::/"))
      continue;
    const auto relative = std::filesystem::path(line.substr(4));
    if (std::ranges::any_of(relative,
                            [](const auto& part) { return part == ".."; }))
      continue;
    for (auto path = root / relative;; path = path.parent_path()) {
      std::ifstream limit_file(path / "memory.max");
      std::ifstream used_file(path / "memory.current");
      std::uint64_t limit = 0, used = 0;
      if ((limit_file >> limit) && (used_file >> used)) {
        // memory.current includes page cache the kernel reclaims under
        // pressure. Count inactive file pages as free; the active ones may
        // still be in use, so they stay charged. Dirty and writeback pages
        // cannot be dropped until written, so they stay charged too. A
        // malformed memory.stat is ignored.
        std::ifstream stat_file(path / "memory.stat");
        std::uint64_t inactive_file = 0, unreclaimable = 0;
        bool found = false, valid = true;
        for (std::string key; stat_file >> key;) {
          std::uint64_t value = 0;
          if (!(stat_file >> value)) {
            valid = false;
            break;
          }
          if (key == "inactive_file") {
            inactive_file = value;
            found = true;
          } else if (key == "file_dirty" || key == "file_writeback") {
            unreclaimable += value;
          }
        }
        if (found && valid)
          used -= std::min(
              used, inactive_file - std::min(inactive_file, unreclaimable));
        available = std::min(available, limit > used ? limit - used : 0);
      }
      if (path == root)
        break;
    }
    break;
  }
  return available;
}

namespace {

/// Host RAM still available, after cgroup limits. Unified-memory device
/// allocations draw from the same RAM, so HIP's device capacity is not used.
std::uint64_t HostAvailableBytes() {
  const long pages = sysconf(_SC_AVPHYS_PAGES);
  const long page_size = sysconf(_SC_PAGESIZE);
  if (pages <= 0 || page_size <= 0)
    return 0;
  std::uint64_t available = std::uint64_t(pages) * page_size;
  std::ifstream meminfo("/proc/meminfo");
  std::ostringstream meminfo_text;
  meminfo_text << meminfo.rdbuf();
  if (const auto parsed = MeminfoAvailableBytes(meminfo_text.str()))
    available = *parsed;
  std::ifstream membership("/proc/self/cgroup");
  std::ostringstream membership_text;
  membership_text << membership.rdbuf();
  return CgroupAvailableBytes("/sys/fs/cgroup", membership_text.str(),
                              available);
}

std::size_t ClampToSize(std::uint64_t bytes) {
  return static_cast<std::size_t>(
      std::min<std::uint64_t>(bytes, std::numeric_limits<std::size_t>::max()));
}

std::string ReadMeminfoText() {
  std::ifstream meminfo("/proc/meminfo");
  std::ostringstream text;
  text << meminfo.rdbuf();
  return text.str();
}

std::optional<std::size_t> SystemMemTotalBytes() {
  const auto total = MeminfoTotalBytes(ReadMeminfoText());
  if (!total.has_value())
    return std::nullopt;
  return ClampToSize(*total);
}

// Prefer a prefix boundary aligned with sparse attention and the large
// prompt kernels. A new checkpoint is optional, its rows never exceed
// what the cache matched. This policy applies only to a new branch.
std::size_t FnSharedGridCut(std::size_t common, std::size_t prompt,
                            std::size_t minimum_shared) {
  constexpr std::size_t grid = 64;
  constexpr std::size_t tail = 128;
  if (common >= prompt || prompt <= tail)
    return 0;
  const auto cut = std::min(common, prompt - tail) / grid * grid;
  return cut >= minimum_shared ? cut : 0;
}

}  // namespace

bool SuperrocCanonicalCache() {
  static const bool on = [] {
    const bool set = ::superroc::core::CanonicalCacheOn();
    if (set)
      Logger::Info("cache", "event=canonical_cache enabled=1");
    return set;
  }();
  return on;
}

std::size_t HostSnapshotBudgetBytes() {
  return ClampToSize(HostAvailableBytes() / 2);
}

std::size_t HostSnapshotCeilingBytes() {
  const auto available = HostAvailableBytes();
  return ClampToSize(available > kHostSnapshotHeadroomBytes
                         ? available - kHostSnapshotHeadroomBytes
                         : 0);
}

std::optional<std::size_t> DefaultSnapshotFloorBytes() {
  const auto total = MeminfoTotalBytes(ReadMeminfoText());
  if (!total.has_value() || *total == 0)
    return std::nullopt;
  constexpr std::uint64_t kCap = std::uint64_t{20} << 30;
  return ClampToSize(std::min(kCap, *total / 6));
}

std::optional<std::size_t> ResolveSnapshotFloorBytes(std::size_t floor_option) {
  if (floor_option == 0)
    return std::nullopt;
  if (floor_option != TextRunnerRamCacheOptions::kAutomaticFloorBytes)
    return floor_option;
  return DefaultSnapshotFloorBytes();
}

std::optional<std::int64_t> SnapshotRoomBytesFromMeminfo(
    std::string_view meminfo, std::size_t floor_bytes) {
  const auto available = MeminfoAvailableBytes(meminfo);
  if (!available.has_value())
    return std::nullopt;
  const std::uint64_t floor = floor_bytes;
  constexpr auto max_room =
      static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
  if (*available >= floor) {
    return static_cast<std::int64_t>(std::min(*available - floor, max_room));
  }
  const std::uint64_t deficit = floor - *available;
  return deficit > max_room ? std::numeric_limits<std::int64_t>::min()
                            : -static_cast<std::int64_t>(deficit);
}

std::optional<std::int64_t> SnapshotRoomBytes(std::size_t floor_bytes) {
  return SnapshotRoomBytesFromMeminfo(ReadMeminfoText(), floor_bytes);
}

std::size_t SystemSnapshotCeilingBytes() {
  const auto available = MeminfoAvailableBytes(ReadMeminfoText());
  if (!available.has_value())
    return HostSnapshotCeilingBytes();
  return ClampToSize(*available > kHostSnapshotHeadroomBytes
                         ? *available - kHostSnapshotHeadroomBytes
                         : 0);
}

namespace {

struct ValidatedRunner {
  std::shared_ptr<TextModelRunner> runner;
  TextRunnerDescriptor descriptor;
  TextRunnerResourceClaim resources;
  std::vector<TextExecutionPlan> plans;
  std::size_t snapshot_automatic_bytes{0};
  std::size_t snapshot_max_bytes{0};
  std::optional<std::size_t> snapshot_floor_bytes;
};

/// True when the floor refuses a snapshot of this size right now. Unreadable
/// memory or a disabled floor never refuses: main's behaviour.
bool FloorRefusesSnapshotBytes(std::optional<std::size_t> floor,
                               std::size_t bytes) {
  if (!floor.has_value())
    return false;
  const auto room = SnapshotRoomBytes(*floor);
  if (!room.has_value())
    return false;
  return *room < 0 || static_cast<std::uint64_t>(*room) < bytes;
}

/// A floor-checked device snapshot. `snapshot` is null with `floor_refused`
/// set when the floor refuses the copy right now; null without it when the
/// runner itself declines.
struct CheckedSnapshot {
  std::unique_ptr<TextRunnerSnapshot> snapshot;
  bool floor_refused = false;
};

/// The single path to a device snapshot on the request path: re-checks the
/// floor immediately before the allocation, then takes the snapshot. Every
/// Snapshot()/SnapshotForPersistence() call goes through here so a new call
/// site cannot forget the check. Runner failures propagate to the caller.
CheckedSnapshot TakeSnapshotChecked(const TextModelRunner& runner,
                                    const TextRunnerState& state,
                                    std::optional<std::size_t> floor_bytes,
                                    std::size_t bytes, bool for_persistence) {
  if (FloorRefusesSnapshotBytes(floor_bytes, bytes))
    return {.snapshot = nullptr, .floor_refused = true};
  if (for_persistence)
    return {.snapshot = runner.SnapshotForPersistence(state)};
  return {.snapshot = runner.Snapshot(state)};
}

std::optional<std::size_t> PerStateReservationBytes(
    const TextRunnerResourceClaim& resources) {
  if (!resources.per_request_state_bytes.has_value() ||
      !resources.temporary_scratch_bytes.has_value()) {
    return std::nullopt;
  }
  if (*resources.per_request_state_bytes >
      std::numeric_limits<std::size_t>::max() -
          *resources.temporary_scratch_bytes) {
    throw std::invalid_argument("text runner resource claim overflows");
  }
  return *resources.per_request_state_bytes +
         *resources.temporary_scratch_bytes;
}

ValidatedRunner ValidateRunner(std::shared_ptr<TextModelRunner> runner,
                               std::size_t state_count) {
  if (runner == nullptr) {
    throw std::invalid_argument("text model runner must not be null");
  }
  if (state_count == 0) {
    throw std::invalid_argument("text runner state count must be at least one");
  }

  auto descriptor = runner->Descriptor();
  if (descriptor.model_id.empty()) {
    throw std::invalid_argument("text runner model ID must not be empty");
  }
  if (descriptor.state_abi.empty()) {
    throw std::invalid_argument("text runner state ABI must not be empty");
  }
  if (descriptor.max_context == 0) {
    throw std::invalid_argument(
        "text runner maximum context must be at least one token");
  }
  if (descriptor.capabilities.fork && !descriptor.capabilities.snapshot) {
    throw std::invalid_argument(
        "text runner fork capability requires snapshot support");
  }
  if (descriptor.persistence.has_value()) {
    if (!descriptor.capabilities.snapshot || !descriptor.capabilities.fork) {
      throw std::invalid_argument(
          "text runner persistence requires snapshot and fork support");
    }
    if (descriptor.persistence->compatibility_identity.empty()) {
      throw std::invalid_argument(
          "text runner persistence identity must not be empty");
    }
    if (descriptor.persistence->payload_version == 0) {
      throw std::invalid_argument(
          "text runner persistence payload version must be nonzero");
    }
  }

  auto resources = runner->ResourceClaim();
  const auto per_state_reservation = PerStateReservationBytes(resources);
  if (resources.state_capacity_bytes.has_value() &&
      per_state_reservation.has_value()) {
    const std::size_t per_request = *per_state_reservation;
    const std::size_t capacity = *resources.state_capacity_bytes;
    if (per_request != 0 && state_count > capacity / per_request) {
      throw std::invalid_argument(
          "text runner request-state claim exceeds state capacity");
    }
  }

  auto plans = runner->SupportedPlans();
  if (plans.empty()) {
    throw std::invalid_argument(
        "text runner must expose at least one execution plan");
  }
  bool supports_serial_single = false;
  for (std::size_t index = 0; index < plans.size(); ++index) {
    const auto& plan = plans[index];
    if (plan.physical_width == 0) {
      throw std::invalid_argument(
          "text runner execution plan width must be at least one");
    }
    if ((plan.kind == TextExecutionPlanKind::kSerial &&
         plan.physical_width != 1) ||
        (plan.kind == TextExecutionPlanKind::kBatched &&
         plan.physical_width < 2)) {
      throw std::invalid_argument(
          "text runner execution plan kind and width are inconsistent");
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (plans[previous] == plan) {
        throw std::invalid_argument(
            "text runner execution plans must be unique");
      }
    }
    supports_serial_single = supports_serial_single ||
                             (plan.kind == TextExecutionPlanKind::kSerial &&
                              plan.physical_width == 1);
  }
  if (!supports_serial_single) {
    throw std::invalid_argument(
        "text runner must support the serial single-request plan");
  }

  return {
      .runner = std::move(runner),
      .descriptor = std::move(descriptor),
      .resources = resources,
      .plans = std::move(plans),
      .snapshot_floor_bytes = std::nullopt,
  };
}

void ReconcileStateBytes(const TextRunnerResourceClaim& resources,
                         const TextRunnerState& state) {
  const auto measured = state.MeasuredResources();
  if (measured.per_request_state_bytes.has_value() &&
      resources.per_request_state_bytes.has_value() &&
      *measured.per_request_state_bytes > *resources.per_request_state_bytes) {
    throw std::runtime_error(
        "text runner measured state exceeds its resource claim");
  }
  if (measured.temporary_scratch_bytes.has_value() &&
      resources.temporary_scratch_bytes.has_value() &&
      *measured.temporary_scratch_bytes > *resources.temporary_scratch_bytes) {
    throw std::runtime_error(
        "text runner measured scratch exceeds its resource claim");
  }
}

std::string_view SnapshotEventActionName(SnapshotEventAction action) noexcept {
  switch (action) {
    case SnapshotEventAction::kRemoved:
      return "removed";
    case SnapshotEventAction::kSkipped:
      return "skipped";
  }
  return "unknown";
}

std::string_view SnapshotEventReasonName(SnapshotEventReason reason) noexcept {
  switch (reason) {
    case SnapshotEventReason::kByteCapacity:
      return "byte_capacity";
    case SnapshotEventReason::kEntryCapacity:
      return "entry_capacity";
    case SnapshotEventReason::kExactReplacement:
      return "exact_replacement";
    case SnapshotEventReason::kCaptureFailure:
      return "capture_failure";
    case SnapshotEventReason::kReservationMismatch:
      return "reservation_mismatch";
    case SnapshotEventReason::kHostFloor:
      return "host_floor";
  }
  return "unknown";
}

void EmitSnapshotEvent(const SnapshotEvent& event) noexcept {
  // Replacing a retained prefix, or dropping one to fit the byte budget, is
  // routine; request summaries already report whether reuse succeeded.
  // Losing one because every entry is taken is not routine: the server holds
  // fewer conversations than the workload rotates through, so it is doing
  // avoidable full re-prefills. Failed captures also need attention.
  if (event.action == SnapshotEventAction::kRemoved &&
      event.reason != SnapshotEventReason::kEntryCapacity &&
      event.reason != SnapshotEventReason::kHostFloor)
    return;
  try {
    std::ostringstream line;
    line << "event=snapshot action=" << SnapshotEventActionName(event.action)
         << " reason=" << SnapshotEventReasonName(event.reason)
         << " bytes=" << event.snapshot_bytes << " tokens=" << event.token_count
         << " retained_bytes=" << event.retained_snapshot_bytes
         << " reserved_bytes=" << event.reserved_snapshot_bytes
         << " capacity_bytes=" << event.capacity_bytes;
    Logger::Warn("cache", line.str());
  } catch (...) {
    // Cache logging must not affect request execution.
  }
}

std::string_view DiskEventActionName(
    ContinuationDiskEventAction action) noexcept {
  switch (action) {
    case ContinuationDiskEventAction::kStored:
      return "stored";
    case ContinuationDiskEventAction::kRestored:
      return "restored";
    case ContinuationDiskEventAction::kMiss:
      return "miss";
    case ContinuationDiskEventAction::kRemoved:
      return "removed";
    case ContinuationDiskEventAction::kSkipped:
      return "skipped";
  }
  return "unknown";
}

std::string_view DiskEventReasonName(
    ContinuationDiskEventReason reason) noexcept {
  switch (reason) {
    case ContinuationDiskEventReason::kSaved:
      return "saved";
    case ContinuationDiskEventReason::kHit:
      return "hit";
    case ContinuationDiskEventReason::kNotFound:
      return "not_found";
    case ContinuationDiskEventReason::kUnsupported:
      return "unsupported";
    case ContinuationDiskEventReason::kByteCapacity:
      return "byte_capacity";
    case ContinuationDiskEventReason::kStagingCapacity:
      return "staging_capacity";
    case ContinuationDiskEventReason::kLru:
      return "lru";
    case ContinuationDiskEventReason::kMinStep:
      return "min_step";
    case ContinuationDiskEventReason::kExactReplacement:
      return "exact_replacement";
    case ContinuationDiskEventReason::kCorrupt:
      return "corrupt";
    case ContinuationDiskEventReason::kChecksumMismatch:
      return "checksum_mismatch";
    case ContinuationDiskEventReason::kUnsafeFile:
      return "unsafe_file";
    case ContinuationDiskEventReason::kIoFailure:
      return "io_failure";
    case ContinuationDiskEventReason::kSerializationFailure:
      return "serialization_failure";
    case ContinuationDiskEventReason::kRestoreFailure:
      return "restore_failure";
    case ContinuationDiskEventReason::kBusy:
      return "busy";
    case ContinuationDiskEventReason::kOtherBuild:
      return "other_build";
  }
  return "unknown";
}

void EmitDiskEvent(const ContinuationDiskEvent& event) noexcept {
  switch (event.reason) {
    case ContinuationDiskEventReason::kHit:
    case ContinuationDiskEventReason::kNotFound:
    case ContinuationDiskEventReason::kExactReplacement:
    case ContinuationDiskEventReason::kBusy:
      return;
    case ContinuationDiskEventReason::kByteCapacity:
      if (event.action == ContinuationDiskEventAction::kRemoved)
        return;
      break;
    default:
      break;
  }
  try {
    std::ostringstream line;
    line << "event=disk_cache action=" << DiskEventActionName(event.action)
         << " reason=" << DiskEventReasonName(event.reason)
         << " file_bytes=" << event.file_bytes
         << " payload_bytes=" << event.payload_bytes
         << " tokens=" << event.token_count
         << " retained_bytes=" << event.retained_bytes
         << " capacity_bytes=" << event.capacity_bytes
         << " staging_capacity_bytes=" << event.staging_capacity_bytes
         << " staging_used_bytes=" << event.staging_used_bytes;
    if (event.reason == ContinuationDiskEventReason::kSaved) {
      line << " write_ms=" << event.elapsed_ms;
      Logger::Info("cache", line.str());
    } else if (event.reason == ContinuationDiskEventReason::kLru ||
               event.reason == ContinuationDiskEventReason::kMinStep) {
      // Staying inside a configured budget or skipping a checkpoint that
      // barely advances is expected operation, but it has to be visible:
      // otherwise a run that evicts every other conversation looks identical
      // to one that never cached anything.
      Logger::Info("cache", line.str());
    } else {
      Logger::Warn("cache", line.str());
    }
  } catch (...) {
    // Cache logging must not affect request execution.
  }
}

ContinuationCache::SnapshotSupport MakeSnapshotSupport(
    ValidatedRunner* validated, TextRunnerRamCacheOptions options) {
  if (validated == nullptr || !validated->descriptor.capabilities.snapshot ||
      !validated->descriptor.capabilities.fork) {
    return {};
  }
  // The floor governs only runners whose prompt copies are standalone
  // device copies: evicting them returns memory to the box. On any other
  // runner the floor is not resolved whatever the flag says (main's
  // capacity, main's ceiling, basis=static); an explicit floor only notes
  // that once, and the server starts normally.
  const bool device_copies =
      validated->descriptor.capabilities.snapshot_device_copies;
  const bool explicit_floor =
      options.floor_bytes != 0 &&
      options.floor_bytes != TextRunnerRamCacheOptions::kAutomaticFloorBytes;
  if (!device_copies && explicit_floor) {
    Logger::Info("cache",
                 "event=snapshot_cache_floor_not_applicable "
                 "reason=shared_session_rows");
  }
  // MemTotal is stable, so the floor resolves once; room re-reads live.
  if (device_copies && explicit_floor) {
    const auto total = SystemMemTotalBytes();
    if (total.has_value() && options.floor_bytes > *total) {
      throw std::invalid_argument(
          "text runner cache floor exceeds host memory");
    }
  }
  const auto floor = device_copies
                         ? ResolveSnapshotFloorBytes(options.floor_bytes)
                         : std::optional<std::size_t>{};
  validated->snapshot_floor_bytes = floor;
  return {
      .restore =
          [validated](ContinuationState& state,
                      const ContinuationSnapshot& snapshot) {
            auto* text_snapshot =
                dynamic_cast<const TextRunnerSnapshot*>(&snapshot);
            if (text_snapshot == nullptr) {
              throw std::invalid_argument(
                  "continuation snapshot is not a text runner snapshot");
            }
            auto& text_state = dynamic_cast<TextRunnerState&>(state);
            validated->runner->RestoreOrFork(text_state, *text_snapshot);
            ReconcileStateBytes(validated->resources, text_state);
          },
      .capacity_bytes =
          [validated, options, floor] {
            const auto resources = validated->runner->ResourceClaim();
            const auto automatic =
                resources.retained_snapshot_capacity_bytes.value_or(0);
            validated->snapshot_automatic_bytes = std::min(
                TextRunnerRamCacheOptions::kAutomaticMaxBytes, automatic);
            validated->snapshot_max_bytes =
                resources.retained_snapshot_ceiling_bytes.value_or(automatic);
            if (!floor.has_value()) {
              // Floor off: main's numbers exactly, cgroup included.
              validated->snapshot_automatic_bytes =
                  std::min(validated->snapshot_automatic_bytes,
                           HostSnapshotBudgetBytes());
              validated->snapshot_max_bytes = std::min(
                  validated->snapshot_max_bytes, HostSnapshotCeilingBytes());
            }
            if (options.capacity_bytes == 0)
              return validated->snapshot_automatic_bytes;
            // An explicit limit is the operator's choice to trade headroom
            // for retention, bounded so the host keeps a fixed reserve.
            return std::min(options.capacity_bytes,
                            validated->snapshot_max_bytes);
          },
      .on_event = EmitSnapshotEvent,
      .room_bytes =
          [floor] {
            return floor.has_value() ? SnapshotRoomBytes(*floor)
                                     : std::optional<std::int64_t>{};
          },
  };
}

}  // namespace

std::string EngineBuildIdentityLine() {
  std::string line = "engine_build=";
  line += superroc::diagnostics::kEngineReleaseVersion;
  line += ' ';
  line += superroc::diagnostics::kEngineRevision;
  line += '\n';
  return line;
}

void AppendEngineBuildIdentity(std::vector<std::uint8_t>& identity) {
  const auto line = EngineBuildIdentityLine();
  identity.insert(identity.end(), line.begin(), line.end());
}

void TextModelRunner::AdvanceBatch(
    std::span<const TextRunnerAdvance> advances) const {
  for (const auto& advance : advances) {
    try {
      Advance(advance.state.get(), advance.token);
    } catch (...) {
      if (!advance.failure)
        throw;
      *advance.failure = std::current_exception();
    }
  }
}

TextDecodeStep TextModelRunner::DecodeStep(
    TextRunnerState& state, std::size_t max_tokens,
    sampling::SamplerState& sampler) const {
  if (max_tokens == 0) {
    throw std::invalid_argument(
        "text runner decode step budget must be at least one token");
  }
  auto selection = SelectNext(state, sampler);
  if (selection.stop) {
    return {
        .selections = {},
        .draft_tokens = 0,
        .draft_accepted_tokens = 0,
        .stop = true,
    };
  }
  const TextRunnerToken token = selection.token;
  Advance(state, token);
  return {
      .selections = {std::move(selection)},
  };
}

std::vector<TextDecodeStep> TextModelRunner::DecodeBatch(
    std::span<const TextRunnerDecode> decodes) const {
  std::vector<TextDecodeStep> steps;
  steps.reserve(decodes.size());
  for (const auto& decode : decodes) {
    try {
      steps.push_back(DecodeStep(decode.state.get(), decode.max_tokens,
                                 decode.sampler.get()));
    } catch (...) {
      TextDecodeStep failed;
      failed.failure = std::current_exception();
      steps.push_back(std::move(failed));
    }
  }
  return steps;
}

std::unique_ptr<TextRunnerSnapshot> TextModelRunner::Snapshot(
    const TextRunnerState&) const {
  throw std::logic_error("text runner does not support snapshots");
}

std::unique_ptr<TextRunnerSnapshot> TextModelRunner::SnapshotForPersistence(
    const TextRunnerState& state) const {
  return Snapshot(state);
}

std::size_t TextModelRunner::SnapshotPayloadBytes(
    const TextRunnerState&) const {
  throw std::logic_error("text runner does not support snapshot sizing");
}

void TextModelRunner::RestoreOrFork(TextRunnerState&,
                                    const TextRunnerSnapshot&) const {
  throw std::logic_error("text runner does not support snapshot restore/fork");
}

std::size_t TextModelRunner::PersistentSnapshotPayloadBytes(
    const TextRunnerSnapshot&) const {
  throw std::logic_error("text runner does not support persistent snapshots");
}

std::size_t TextModelRunner::SerializePersistentSnapshot(
    const TextRunnerSnapshot&, std::span<std::uint8_t>) const {
  throw std::logic_error("text runner does not support persistent snapshots");
}

void TextModelRunner::RestorePersistentSnapshot(
    TextRunnerState&, std::span<const std::uint8_t>) const {
  throw std::logic_error("text runner does not support persistent snapshots");
}

std::unique_ptr<ComponentCacheResources>
TextModelRunner::CreateComponentCacheResources(cache::ResourceLedger&,
                                               std::size_t) const {
  throw std::logic_error("text runner has no component cache provider");
}
std::unique_ptr<TextRunnerState> TextModelRunner::BindComponentState(
    cache::Adapter&, cache::Slot&) const {
  throw std::logic_error("text runner has no component execution facade");
}
void TextModelRunner::ReconcileComponentState(TextRunnerState&,
                                              std::size_t) const {
  throw std::logic_error("text runner has no component position binding");
}

namespace {
// Opt-in grid checkpoint count (read once; integer 0..4;
// unset or invalid = 4, the previous default).
std::size_t CacheGridCheckpoints() {
  static const std::size_t n = [] {
    const char* e = std::getenv("SUPERROC_CACHE_GRID_CHECKPOINTS");
    if (e == nullptr)
      return std::size_t{4};
    if (std::strcmp(e, "0") == 0)
      return std::size_t{0};
    if (std::strcmp(e, "1") == 0)
      return std::size_t{1};
    if (std::strcmp(e, "2") == 0)
      return std::size_t{2};
    if (std::strcmp(e, "3") == 0)
      return std::size_t{3};
    if (std::strcmp(e, "4") == 0)
      return std::size_t{4};
    return std::size_t{4};
  }();
  return n;
}
}  // namespace

struct TextRunnerPool::Impl {
  static constexpr std::size_t kIntermediateCheckpoints = 4;
  Impl(std::shared_ptr<TextModelRunner> model_runner, std::size_t state_count,
       std::optional<TextRunnerDiskCacheOptions> disk_cache_options,
       TextRunnerRamCacheOptions ram_cache_options)
      : validated(ValidateRunner(std::move(model_runner), state_count)) {
    if (SuperrocCanonicalCache()) {
      const auto capabilities = validated.runner->Descriptor().capabilities;
      // The planner, the step-budget rule and shared checkpoints all cut on
      // multiples of 64 rows.
      if (capabilities.canonical_min_pass_rows > 64)
        throw std::logic_error(
            "canonical_min_pass_rows above 64 is not supported");
      if (capabilities.canonical_min_pass_rows != 0 &&
          !validated.runner->UsesComponentCache())
        throw std::logic_error(
            "canonical_min_pass_rows needs a component-cache runner");
      // Without prompt snapshots there is no prompt checkpoint to go back
      // to: such a runner keeps continuing from its own last state.
      if (capabilities.prefix_reuse &&
          !(capabilities.snapshot && capabilities.fork))
        Logger::Warn("cache",
                     "event=canonical_cache_not_applied "
                     "reason=no_prompt_snapshots");
    }
    if (validated.runner->UsesComponentCache()) {
      const auto resources = validated.runner->ResourceClaim();
      const auto automatic =
          resources.retained_snapshot_capacity_bytes.value_or(0);
      const auto ceiling =
          resources.retained_snapshot_ceiling_bytes.value_or(automatic);
      const auto requested =
          ram_cache_options.capacity_bytes
              ? ram_cache_options.capacity_bytes
              : std::min(TextRunnerRamCacheOptions::kAutomaticMaxBytes,
                         automatic);
      // This is an upper bound. Providers commit backing only after their
      // slots allocate and the cache observes remaining host capacity. The
      // state claim includes lazy image/rollback storage, not startup usage.
      // The cache directory is owned by exactly one process (the LOCK file's
      // flock); an automatic --cache-disk falls back to RAM when another
      // server owns it, an explicit directory fails as before.
      try {
        component_cache = std::make_unique<ComponentTextCache>(
            validated.runner, state_count, std::min(requested, ceiling),
            disk_cache_options, !ram_cache_options.capacity_bytes);
      } catch (const std::exception& error) {
        if (disk_cache_options == std::nullopt ||
            !disk_cache_options->automatic ||
            std::string(error.what()).find("ownership unavailable") ==
                std::string::npos) {
          throw;
        }
        Logger::Warn("cache",
                     "event=cache_disk_auto action=ram_only "
                     "reason=owned_by_other_server dir=" +
                         disk_cache_options->directory.string());
        component_cache = std::make_unique<ComponentTextCache>(
            validated.runner, state_count, std::min(requested, ceiling),
            std::nullopt, !ram_cache_options.capacity_bytes);
      }
      if (disk_cache_options) {
        shared_prefix_min_tokens = disk_cache_options->shared_prefix_min_tokens;
        shared_prefix_max_boundaries =
            disk_cache_options->shared_prefix_max_boundaries;
      }
      return;
    }
    cache = std::make_unique<ContinuationCache>(
        state_count,
        [this] {
          auto state = validated.runner->CreateState();
          if (!state)
            throw std::runtime_error("text runner state factory returned null");
          ReconcileStateBytes(validated.resources, *state);
          return state;
        },
        MakeSnapshotSupport(&validated, ram_cache_options),
        TextRunnerRamCacheOptions::kMaxEntries);
    snapshot_floor_bytes = validated.snapshot_floor_bytes;
    // Entry and byte limits constrain retention independently of session count.
    if (validated.descriptor.capabilities.snapshot) {
      // Report the same post-allocation limits that selected the capacity.
      const auto floor = validated.snapshot_floor_bytes;
      const auto live_room =
          floor.has_value() ? SnapshotRoomBytes(*floor) : std::nullopt;
      const std::int64_t room = live_room.value_or(0);
      Logger::Info(
          "cache",
          "event=snapshot_cache_configured sessions=" +
              std::to_string(state_count) + " snapshot_entries=" +
              std::to_string(cache->entry_capacity()) + " capacity_bytes=" +
              std::to_string(cache->snapshot_capacity_bytes()) +
              " automatic_bytes=" +
              std::to_string(validated.snapshot_automatic_bytes) +
              " max_bytes=" + std::to_string(validated.snapshot_max_bytes) +
              " floor_bytes=" + std::to_string(floor.value_or(0)) +
              " room_bytes=" + std::to_string(room) +
              " basis=" + (floor.has_value() ? "system_memory" : "static"));
      if (floor.has_value() && live_room.has_value() && *live_room <= 0) {
        // The cache cannot grow from here: say so once, at load, where the
        // operator looks. available = room + floor (room is avail - floor,
        // unclamped at these magnitudes).
        Logger::Warn(
            "cache",
            "event=snapshot_cache_floor_binds_at_load floor_bytes=" +
                std::to_string(*floor) + " available_bytes=" +
                std::to_string(*live_room + static_cast<std::int64_t>(*floor)));
      }
    }
    if (disk_cache_options.has_value()) {
      if (!validated.descriptor.persistence.has_value()) {
        if (!disk_cache_options->automatic) {
          throw std::invalid_argument(
              "text runner does not support persistent snapshots");
        }
        // The automatic tier is a default: this runner has no persistence
        // descriptor, so the server warns and stays in RAM.
        Logger::Warn(
            "cache",
            "event=cache_disk_auto action=ram_only reason=no_disk_tier "
            "family=" +
                validated.descriptor.model_id);
        disk_cache_options.reset();
      }
    }
    if (disk_cache_options.has_value()) {
      disk_store = std::make_shared<ContinuationDiskStore>(
          ContinuationDiskStoreOptions{
              .directory = std::move(disk_cache_options->directory),
              .capacity_bytes = disk_cache_options->capacity_bytes,
              .staging_capacity_bytes =
                  disk_cache_options->staging_capacity_bytes,
              .min_checkpoint_step_tokens =
                  disk_cache_options->min_checkpoint_step_tokens,
          },
          EmitDiskEvent);
      Logger::Info("cache",
                   "event=disk_cache_configured capacity_bytes=" +
                       std::to_string(disk_store->capacity_bytes()) +
                       " staging_capacity_bytes=" +
                       std::to_string(disk_store->staging_capacity_bytes()));
      shared_prefix_min_tokens = disk_cache_options->shared_prefix_min_tokens;
      shared_prefix_max_boundaries =
          disk_cache_options->shared_prefix_max_boundaries;
    }
  }

  ValidatedRunner validated;
  std::unique_ptr<ContinuationCache> cache;
  std::unique_ptr<ComponentTextCache> component_cache;
  // Publish a live checkpoint before another admission can fall back to the
  // older prompt snapshot. Decode/prefill work never holds this mutex.
  std::timed_mutex admission_mutex;
  std::shared_ptr<ContinuationDiskStore> disk_store;
  std::size_t shared_prefix_min_tokens{0};
  std::size_t shared_prefix_max_boundaries{0};
  std::optional<std::size_t> snapshot_floor_bytes;
};

std::shared_ptr<const sampling::TokenConstraint>
TextModelRunner::BindConstraint(
    std::shared_ptr<const sampling::JsonConstraint> grammar) const {
  const std::lock_guard lock(constraint_mutex_);
  for (const auto& binding : constraints_)
    if (binding->grammar == grammar)
      return binding;
  if (!constraint_vocabulary_)
    constraint_vocabulary_ = BuildConstraintVocabulary();
  if (!constraint_vocabulary_)
    throw std::invalid_argument("model does not support structured output");
  auto binding = std::make_shared<sampling::TokenConstraint>();
  binding->grammar = std::move(grammar);
  binding->vocabulary = constraint_vocabulary_;
  if (constraints_.size() >= 4)
    constraints_.erase(constraints_.begin());
  constraints_.push_back(binding);
  return binding;
}

std::size_t TextModelRunner::PrepareConstraintVocabulary() const {
  const std::lock_guard lock(constraint_mutex_);
  if (!constraint_vocabulary_)
    constraint_vocabulary_ = BuildConstraintVocabulary();
  return constraint_vocabulary_ ? constraint_vocabulary_->size() : 0;
}

std::vector<TextRunnerToken> TextModelRunner::TokenizeRawPrompt(
    std::string_view text) const {
  auto tokens = Tokenize(text);
  if (const auto bos = RawPromptBos();
      bos.has_value() && (tokens.empty() || tokens.front() != *bos)) {
    tokens.insert(tokens.begin(), *bos);
  }
  return tokens;
}

std::shared_ptr<const sampling::ReasoningBudget>
TextModelRunner::BuildReasoningBudget(
    std::size_t tokens, std::span<const TextRunnerToken> prompt) const {
  const auto tags = ReasoningBudgetTags();
  const auto start = TokenizeControl(tags.start);
  auto forced = TokenizeControl(tags.forced_end);
  if (start.size() != 1 || forced.empty())
    return nullptr;
  // An opt-in closing message emits first, then the forced end, exactly once
  // per forcing; the forcing counters below run through the longer sequence.
  const auto& message = ReasoningCloseMessageTokens();
  auto budget = std::make_shared<sampling::ReasoningBudget>();
  budget->tokens = tokens;
  budget->forced.assign(message.begin(), message.end());
  budget->forced.insert(budget->forced.end(), forced.begin(), forced.end());
  for (const auto end : tags.ends) {
    const auto token = TokenizeControl(end);
    if (token.size() != 1)
      return nullptr;
    budget->ends.push_back(token.front());
  }
  // llama.cpp counts the generation prompt after the start tag, such as the
  // newline after Qwen's <think>.
  const auto opened =
      std::ranges::find(prompt.rbegin(), prompt.rend(), start.front());
  if (opened != prompt.rend())
    budget->prompt.assign(opened.base(), prompt.end());
  const std::lock_guard lock(constraint_mutex_);
  if (!partial_utf8_ && VocabularySize() != 0) {
    auto partial = std::make_shared<std::vector<bool>>(VocabularySize());
    for (TextRunnerToken token = 0; token < partial->size(); ++token) {
      // As llama.cpp common_utf8_is_complete: the last lead byte within the
      // final four bytes must have all of its continuation bytes.
      const auto text = Decode(std::span(&token, 1));
      bool complete = text.empty();
      for (std::size_t i = 1; i <= std::min<std::size_t>(4, text.size()); ++i) {
        const auto byte = static_cast<unsigned char>(text[text.size() - i]);
        if ((byte & 0xC0U) != 0x80U) {
          complete = i >= (byte >= 0xF0U   ? 4U
                           : byte >= 0xE0U ? 3U
                           : byte >= 0xC0U ? 2U
                                           : 1U);
          break;
        }
      }
      (*partial)[token] = !complete;
    }
    partial_utf8_ = std::move(partial);
  }
  budget->partial_utf8 = partial_utf8_;
  return budget;
}

// SUPERROC_REASONING_LOOP_GUARD=<min_period>:<max_period>:<repeats>, as in
// BuildReasoningBudget's example 16:512:3: while still reasoning, the guard
// fires when the last P*repeats generated reasoning tokens are `repeats`
// identical copies of one P-token block, for some P in the range, and emits
// the same forced end the budget would. Unset or empty keeps every request on
// today's code path. Read once; a malformed value is a startup error.
std::optional<sampling::ReasoningLoopGuardPeriods>
SharedReasoningLoopGuardPeriods() {
  static const std::optional<sampling::ReasoningLoopGuardPeriods> periods =
      []() -> std::optional<sampling::ReasoningLoopGuardPeriods> {
    const char* text =
        ::superroc::core::GetEnv("SUPERROC_REASONING_LOOP_GUARD");
    if (text == nullptr || *text == '\0')
      return std::nullopt;
    sampling::ReasoningLoopGuardPeriods parsed;
    try {
      parsed = sampling::ParseReasoningLoopGuardPeriods(text);
    } catch (const std::exception& error) {
      throw std::runtime_error(
          std::string("invalid SUPERROC_REASONING_LOOP_GUARD: ") +
          error.what());
    }
    // A valid setting is worth one line, like SUPERROC_TAIL_CAPTURE.
    std::fprintf(stderr,
                 "SUPERROC_REASONING_LOOP_GUARD=%s: reasoning loop guard "
                 "enabled\n",
                 text);
    return parsed;
  }();
  return periods;
}

namespace {

// Set once at server startup when `--reasoning-close-message` is given; the
// flag wins over the variable. Read on every build: set before serving, so no
// lock is needed on the request path.
std::string& ReasoningCloseMessageOverride() {
  static std::string override;
  return override;
}

bool& ReasoningCloseMessageOverridden() {
  static bool overridden = false;
  return overridden;
}

// Leading whitespace (`space`, `tab`, `newline`) and trailing `,.!?:;`
// removed; the remainder must equal the word exactly (case-sensitive).
std::string NormalizeReasoningBanToken(std::string text) {
  std::size_t begin = 0;
  while (begin < text.size() &&
         (text[begin] == ' ' || text[begin] == '\t' || text[begin] == '\n'))
    ++begin;
  std::size_t end = text.size();
  while (end > begin && (text[end - 1] == ',' || text[end - 1] == '.' ||
                         text[end - 1] == '!' || text[end - 1] == '?' ||
                         text[end - 1] == ':' || text[end - 1] == ';'))
    --end;
  return text.substr(begin, end - begin);
}

}  // namespace

void SetSharedReasoningCloseMessage(std::string text) {
  ReasoningCloseMessageOverride() = std::move(text);
  ReasoningCloseMessageOverridden() = true;
}

std::string SharedReasoningCloseMessageText() {
  if (ReasoningCloseMessageOverridden())
    return ReasoningCloseMessageOverride();
  const char* text =
      ::superroc::core::GetEnv("SUPERROC_REASONING_CLOSE_MESSAGE");
  return text != nullptr ? text : "";
}

std::vector<std::string> SharedReasoningWordBanWords() {
  static const std::vector<std::string> words = []() {
    std::vector<std::string> parsed;
    const char* text = ::superroc::core::GetEnv("SUPERROC_REASONING_BAN");
    if (text == nullptr || *text == '\0')
      return parsed;
    std::string_view remaining(text);
    while (!remaining.empty()) {
      const auto comma = remaining.find(',');
      const std::string_view word = comma == std::string_view::npos
                                        ? remaining
                                        : remaining.substr(0, comma);
      if (!word.empty())
        parsed.emplace_back(word);
      if (comma == std::string_view::npos)
        break;
      remaining.remove_prefix(comma + 1);
    }
    return parsed;
  }();
  return words;
}

std::shared_ptr<const sampling::ReasoningLoopGuard>
TextModelRunner::BuildReasoningLoopGuard(
    sampling::ReasoningLoopGuardPeriods periods) const {
  const auto tags = ReasoningBudgetTags();
  const auto start = TokenizeControl(tags.start);
  auto forced = TokenizeControl(tags.forced_end);
  if (start.size() != 1 || forced.empty())
    return nullptr;
  auto guard = std::make_shared<sampling::ReasoningLoopGuard>();
  guard->min_period = periods.min_period;
  guard->max_period = periods.max_period;
  guard->repeats = periods.repeats;
  // Same closing message as the budget's forcing: message first, forced end
  // second, so the two forcings compose token for token.
  const auto& message = ReasoningCloseMessageTokens();
  guard->forced.assign(message.begin(), message.end());
  guard->forced.insert(guard->forced.end(), forced.begin(), forced.end());
  for (const auto end : tags.ends) {
    const auto token = TokenizeControl(end);
    if (token.size() != 1)
      return nullptr;
    guard->ends.push_back(token.front());
  }
  // Same table BuildReasoningBudget builds: as in llama.cpp
  // common_utf8_is_complete, the last lead byte within the final four bytes
  // must have all of its continuation bytes.
  const std::lock_guard lock(constraint_mutex_);
  if (!partial_utf8_ && VocabularySize() != 0) {
    auto partial = std::make_shared<std::vector<bool>>(VocabularySize());
    for (TextRunnerToken token = 0; token < partial->size(); ++token) {
      const auto text = Decode(std::span(&token, 1));
      bool complete = text.empty();
      for (std::size_t i = 1; i <= std::min<std::size_t>(4, text.size()); ++i) {
        const auto byte = static_cast<unsigned char>(text[text.size() - i]);
        if ((byte & 0xC0U) != 0x80U) {
          complete = i >= (byte >= 0xF0U   ? 4U
                           : byte >= 0xE0U ? 3U
                           : byte >= 0xC0U ? 2U
                                           : 1U);
          break;
        }
      }
      (*partial)[token] = !complete;
    }
    partial_utf8_ = std::move(partial);
  }
  guard->partial_utf8 = partial_utf8_;
  return guard;
}

// Tokenized once per process with the runner's normal tokenizer (not control
// text, so vendor prose tokenizes as the model reads it). Empty when unset.
const std::vector<TextRunnerToken>&
TextModelRunner::ReasoningCloseMessageTokens() const {
  const std::lock_guard lock(constraint_mutex_);
  if (!close_message_built_) {
    close_message_built_ = true;
    const std::string text = SharedReasoningCloseMessageText();
    if (!text.empty() && VocabularySize() != 0) {
      close_message_tokens_ = Tokenize(text);
      if (close_message_tokens_.empty()) {
        std::fprintf(stderr,
                     "SUPERROC_REASONING_CLOSE_MESSAGE: message tokenizes to "
                     "no tokens; closing without a message\n");
      } else {
        std::fprintf(stderr,
                     "SUPERROC_REASONING_CLOSE_MESSAGE: %zu tokens precede "
                     "the forced reasoning end\n",
                     close_message_tokens_.size());
      }
    }
  }
  return close_message_tokens_;
}

// At process start (after load, before serving), the ban builds the set of
// vocabulary tokens whose decoded text, with leading whitespace removed and
// trailing `,.!?:;` removed, equals one of the words exactly. One log line
// per word with its token count; a word with no match is logged and skipped,
// and zero matches overall leaves the ban off.
std::shared_ptr<const sampling::ReasoningWordBan>
TextModelRunner::BuildReasoningWordBan() const {
  const std::lock_guard lock(constraint_mutex_);
  if (!word_ban_built_) {
    word_ban_built_ = true;
    const auto words = SharedReasoningWordBanWords();
    if (!words.empty() && VocabularySize() != 0) {
      const auto tags = ReasoningBudgetTags();
      std::vector<sampling::TokenId> ends;
      for (const auto end : tags.ends) {
        const auto token = TokenizeControl(end);
        if (token.size() != 1) {
          ends.clear();
          break;
        }
        ends.push_back(token.front());
      }
      if (!ends.empty()) {
        auto ban = std::make_shared<sampling::ReasoningWordBan>();
        ban->banned.assign(VocabularySize(), false);
        ban->ends = std::move(ends);
        std::size_t matched = 0;
        for (const auto& word : words) {
          std::size_t count = 0;
          for (TextRunnerToken token = 0;
               token < static_cast<TextRunnerToken>(ban->banned.size());
               ++token) {
            const auto text = Decode(std::span(&token, 1));
            if (NormalizeReasoningBanToken(text) == word) {
              ban->banned[token] = true;
              ++count;
            }
          }
          std::fprintf(stderr,
                       "SUPERROC_REASONING_BAN: word '%s' matches %zu tokens\n",
                       word.c_str(), count);
          matched += count;
        }
        if (matched != 0)
          word_ban_ = std::move(ban);
        else
          std::fprintf(stderr,
                       "SUPERROC_REASONING_BAN: no word matches any token; "
                       "the ban is off\n");
      }
    }
  }
  return word_ban_;
}

void TextModelRunner::StreamPersistentSnapshot(
    const TextRunnerSnapshot& snapshot, const SnapshotSink& sink) const {
  std::vector<std::uint8_t> payload(PersistentSnapshotPayloadBytes(snapshot));
  if (SerializePersistentSnapshot(snapshot, payload) != payload.size()) {
    throw std::runtime_error("persistent snapshot byte count mismatch");
  }
  sink(payload);
}

struct TextRunnerPool::Request::Impl {
  Impl(std::shared_ptr<TextModelRunner> model_runner,
       std::shared_ptr<ContinuationDiskStore> persistent_store,
       ServingCacheLease state_lease,
       std::vector<TextRunnerToken> prompt_tokens,
       std::vector<std::size_t> shared_prefix_boundaries,
       const sampling::SamplingConfig& sampling_config,
       std::shared_ptr<const TextPromptContext> prompt_context,
       std::size_t cache_prefix_tokens, bool overlap_snapshots,
       std::optional<std::size_t> floor)
      : runner(std::move(model_runner)),
        disk_store(std::move(persistent_store)),
        lease(std::move(state_lease)),
        prompt(std::move(prompt_tokens)),
        boundaries(std::move(shared_prefix_boundaries)),
        prefill_offset(lease.cached_tokens()),
        decode_ready(prefill_offset == prompt.size()),
        sampler(sampling_config, prompt),
        context(std::move(prompt_context)),
        retain_fallback(cache_prefix_tokens != 0),
        overlap_snapshots(overlap_snapshots),
        floor_bytes(floor) {
    // On a warm continuation the reused frontier is already a safe fallback.
    // Freeze it before prefill, then retain this turn's own stable boundary
    // before mutable assistant framing.
    auto count = cache_prefix_tokens == 0 ? prompt.size() : cache_prefix_tokens;
    // A newly consumed image needs its own stable checkpoint. Otherwise the
    // next assistant turn can invalidate the complete prompt's framing and
    // force the image through prefill again from the older text frontier.
    const bool new_images =
        context && !std::ranges::equal(context->CacheIdentity(prefill_offset),
                                       context->CacheIdentity(count));
    // A component capture copies the whole private state, so freezing a live
    // frontier just before a nearby stable boundary doubles the synchronous
    // cost of each tool-loop turn. Only an edit inside that gap would need
    // the frontier; it falls back to an earlier boundary instead.
    constexpr std::size_t kNearbyStableTokens = 64;
    const bool nearby_stable = lease.component() && prefill_offset < count &&
                               count - prefill_offset <= kNearbyStableTokens;
    if (retain_fallback && lease.cache_hit() && prefill_offset <= count &&
        !new_images && !nearby_stable) {
      // Freezing the reused frontier must not cost this turn its own stable
      // boundary. A client that rewrites the assistant turn, as one dropping
      // reasoning does, diverges after that boundary, so retaining only the
      // frontier pins every later turn to the same early position and the
      // re-prefilled tail grows for the rest of the conversation.
      if (prefill_offset < count)
        stable_prefix_position = count;
      count = prefill_offset;
    }
    if (lease.restored_from_disk() && prefill_offset == prompt.size())
      count = prompt.size();
    // Cancellation can leave a component live frontier past the stable
    // checkpoint. That earlier state cannot be captured here; keep its
    // immutable fallback and freeze the complete prompt before decoding.
    if (lease.component() && prefill_offset > count)
      count = prompt.size();
    snapshot_tokens.reserve(prompt.size());
    snapshot_tokens.assign(prompt.begin(), prompt.begin() + count);
    // A live continuation can already be beyond the desired snapshot point.
    // Keep its existing immutable checkpoint; never snapshot mismatched state.
    prompt_snapshot_attempted = prefill_offset > count;
    auto& state = dynamic_cast<TextRunnerState&>(lease.state());
    if (lease.cache_hit()) {
      runner->PreparePrefixReuse(
          state,
          std::span<const TextRunnerToken>(prompt).first(prefill_offset));
    }
    ngram_baseline = runner->NgramRows(state);
    const auto capabilities = runner->Descriptor().capabilities;
    // Component adapters supply their own pass boundaries below. Building the
    // generic plan first only repeats prefix lookups before discarding it.
    // inkling2 keeps the intermediate grid
    // checkpoints like every other family (each is a full prompt snapshot
    // at an interior position); a later request sharing only a prefix
    // reuses them. The SkipsIntermediatePromptCheckpoints hook stays
    // default-false for all families.
    if (!lease.component() && capabilities.incremental_prefill &&
        capabilities.prefix_reuse && capabilities.snapshot &&
        capabilities.fork && !runner->SkipsIntermediatePromptCheckpoints()) {
      // A reused frontier already bounds the work lost on an edit. Do not
      // split a short continuation just to copy a nearby grid checkpoint.
      // Cold long prompts still retain the last grid point for late edits.
      // A grid point just before the prompt end saves little on an edit but
      // would split the final prefill pass and store another snapshot.
      // The cuts are a function of the prompt and the reused frontier only,
      // never of what the store already holds: a prompt pass cut at a row
      // and one that is not are different computations (other GEMM tiles,
      // other attention launches), so skipping a point whose snapshot exists
      // gave a repeat of the same prompt, even with cache_prompt false, a
      // different reply from its first serve. A point that is already
      // stored is still cut; the capture at it sees the snapshot and copies
      // nothing (CaptureBoundarySnapshotNow).
      const std::size_t interval = runner->PromptCheckpointInterval();
      constexpr std::size_t tail = 128;
      const auto grid_points = (prompt.size() - 1) / interval;
      const auto count = std::min(grid_points, CacheGridCheckpoints());
      for (std::size_t point = 1; point <= count; ++point) {
        const auto position = grid_points * point / count * interval;
        if (position > prefill_offset &&
            position - prefill_offset >= interval &&
            prompt.size() - position > tail &&
            position != snapshot_tokens.size() &&
            position != stable_prefix_position)
          checkpoints.push_back(position);
      }
      // Optional late point before a short closing tail (see
      // SuperrocTailCaptureTokens): same body, different last instruction.
      if (const std::size_t late = SuperrocTailCaptureTokens();
          late != 0 && prompt.size() > late) {
        const std::size_t position = (prompt.size() - late) / 64 * 64;
        if (position > prefill_offset && position - prefill_offset >= 512 &&
            position != snapshot_tokens.size() &&
            position != stable_prefix_position &&
            std::ranges::find(checkpoints, position) == checkpoints.end()) {
          checkpoints.push_back(position);
          std::ranges::sort(checkpoints);
        }
      }
    }
    if (lease.component()) {
      // Canonical cache on a runner whose state depends on the cut points:
      // this request is cut and checkpointed only on allowed positions: the
      // planned ones, step ends (Prefill) and a checkpoint shared with a
      // waiting request (ShareCheckpoint). The stable boundary, the complete
      // prompt and the disk tier's shared-prefix boundaries are neither cut
      // at nor kept. The only capture inside a pass is the planned checkpoint
      // of the last pass (Prefill, PrefillThroughBoundary).
      const std::size_t min_pass =
          SuperrocCanonicalCache() ? capabilities.canonical_min_pass_rows : 0;
      if (min_pass != 0) {
        canonical_min_pass = min_pass;
        // Only a cache filled without the switch (a disk tier from an
        // earlier run) holds checkpoints on other positions.
        if (prefill_offset % 64 != 0)
          Logger::Warn("cache", "event=canonical_frontier_off_grid tokens=" +
                                    std::to_string(prefill_offset));
        boundaries.clear();
        stable_prefix_position = 0;
        snapshot_tokens.assign(prompt.begin(), prompt.begin() + prefill_offset);
        prompt_snapshot_attempted = true;
      }
      checkpoints = lease.PlannedCaptures(cache_prefix_tokens, min_pass);
    }
  }

  ~Impl() {
    // The worker borrows this lease's state; join before any field is
    // destroyed.
    if (snapshot_future.valid())
      snapshot_future.wait();
  }

  void CapturePromptSnapshot(bool wait = true) noexcept {
    if (boundary_capture) {
      if (!wait && snapshot_future.wait_for(std::chrono::seconds(0)) !=
                       std::future_status::ready)
        return;
      FinishSnapshot();
    }
    if (!prompt_snapshot_attempted)
      StartPromptSnapshot(wait);
    if (snapshot_future.valid()) {
      if (!wait && snapshot_future.wait_for(std::chrono::seconds(0)) !=
                       std::future_status::ready)
        return;
      FinishSnapshot();
    }
    if (canonical_min_pass == 0 && prompt_snapshot_attempted &&
        prefill_offset == snapshot_tokens.size() &&
        snapshot_tokens.size() < prompt.size()) {
      AdvancePromptTarget();
    }
  }

  // An in-pass capture whose reservation was refused: the pass still runs
  // through its row; only the copy is dropped. Counted and logged once.
  void DropInPassCapture(const char* kind, std::size_t position,
                         const char* reason) noexcept {
    ++snapshot_metrics.dropped_in_pass_captures;
    try {
      Logger::Info("cache", std::string("event=in_pass_capture_dropped kind=") +
                                kind + " position=" + std::to_string(position) +
                                " reason=" + reason);
    } catch (...) {
    }
  }

  void AdvancePromptTarget() noexcept {
    // With a cut rule there is no prompt target to move (see the
    // constructor); the planned cuts are captured as boundary snapshots.
    if (canonical_min_pass != 0)
      return;
    // Dual in-pass capture: publish ascending — the
    // earlier P as history first, then the stable boundary as today. A
    // refused or failed P publish never blocks the stable boundary.
    if (pair_snapshot) {
      try {
        snapshot_metrics.snapshot_bytes +=
            lease.PublishSecondSnapshot(pair_tokens, pair_snapshot, false);
      } catch (...) {
        lease.SkipSnapshot(SnapshotEventReason::kCaptureFailure, pair_bytes,
                           pair_position);
      }
    }
    pair_snapshot.reset();
    pair_tokens.clear();
    pair_position = 0;
    pair_bytes = 0;
    // Keep both the branching fallback and the complete prompt. The latter
    // is captured after first-token publication, as for ordinary requests.
    // Admission may refuse it without discarding the fallback.
    if (prompt_snapshot && retain_snapshot) {
      try {
        snapshot_metrics.snapshot_bytes +=
            lease.PublishSnapshot(snapshot_tokens, std::move(prompt_snapshot),
                                  fallback_position != 0);
      } catch (...) {
        lease.SkipSnapshot(SnapshotEventReason::kCaptureFailure, snapshot_bytes,
                           snapshot_tokens.size());
      }
    }
    prompt_snapshot.reset();
    retain_snapshot = false;
    fallback_position = snapshot_tokens.size();
    // Take this turn's stable boundary next, before the complete prompt.
    // The boundary is a prefix of whatever the client sends next, while the
    // complete prompt ends in assistant framing the client may rewrite.
    if (stable_prefix_position > snapshot_tokens.size() &&
        stable_prefix_position < prompt.size()) {
      snapshot_tokens.assign(prompt.begin(),
                             prompt.begin() + stable_prefix_position);
      stable_prefix_position = 0;
    } else {
      snapshot_tokens = prompt;
    }
    prompt_snapshot_attempted = false;
  }

  void StartPromptSnapshot(bool wait) noexcept {
    if (prompt_snapshot_attempted || prefill_offset != snapshot_tokens.size()) {
      return;
    }
    prompt_snapshot_attempted = true;
    if (skip_private_copies)
      return;

    TextRunnerCapabilities capabilities;
    try {
      capabilities = runner->Descriptor().capabilities;
    } catch (...) {
      return;
    }
    if (!capabilities.prefix_reuse || !capabilities.snapshot ||
        !capabilities.fork) {
      if (Logger::Enabled(LogLevel::kDebug)) {
        std::ostringstream line;
        line << "event=prompt_snapshot_skip reason=capabilities tokens="
             << snapshot_tokens.size();
        Logger::Debug("cache", line.str());
      }
      return;
    }
    if (lease.cache_hit() && !lease.restored_from_disk() &&
        lease.cached_tokens() == snapshot_tokens.size() &&
        lease.HasSnapshotFor(snapshot_tokens)) {
      if (Logger::Enabled(LogLevel::kDebug)) {
        std::ostringstream line;
        line << "event=prompt_snapshot_skip reason=ram_hit tokens="
             << snapshot_tokens.size();
        Logger::Debug("cache", line.str());
      }
      return;
    }

    const TextRunnerState* state = nullptr;
    try {
      state = &dynamic_cast<const TextRunnerState&>(lease.state());
    } catch (...) {
      return;
    }
    snapshot_bytes = 0;
    try {
      const auto checkpoint_position = runner->CheckpointPosition(*state);
      if (checkpoint_position != snapshot_tokens.size()) {
        if (Logger::Enabled(LogLevel::kDebug)) {
          std::ostringstream line;
          line
              << "event=prompt_snapshot_skip reason=checkpoint_position tokens="
              << snapshot_tokens.size() << " position=" << checkpoint_position;
          Logger::Debug("cache", line.str());
        }
        lease.SkipSnapshot(SnapshotEventReason::kCaptureFailure, 0,
                           snapshot_tokens.size());
        return;
      }
      snapshot_bytes = lease.component() ? lease.CaptureBytes()
                                         : runner->SnapshotPayloadBytes(*state);
    } catch (...) {
      lease.SkipSnapshot(SnapshotEventReason::kCaptureFailure, 0,
                         snapshot_tokens.size());
      return;
    }

    retain_snapshot = false;
    try {
      retain_snapshot = lease.TryReserveSnapshot(
          snapshot_bytes, snapshot_tokens.size(),
          retain_fallback && (fallback_position == 0 ||
                              snapshot_tokens.size() == prompt.size()),
          retain_fallback && snapshot_tokens.size() == prompt.size()
              ? SnapshotPurpose::kRetry
              : SnapshotPurpose::kContinuation,
          snapshot_tokens);
    } catch (...) {
      return;
    }
    if (!retain_snapshot) {
      try {
        if (!disk_store)
          return;
        // Copying device state only for disk is costly on the request path.
        // Skip it when the disk store would discard the checkpoint anyway.
        if (disk_store->WithinCheckpointStep(
                *runner, snapshot_tokens,
                InputIdentity(snapshot_tokens.size())))
          return;
        disk_capture = disk_store->ReserveCapture(
            *runner, snapshot_tokens.size(), snapshot_bytes,
            InputIdentity(snapshot_tokens.size()));
        if (!disk_capture)
          return;
      } catch (...) {
        return;
      }
    }

    // Re-check right before the device allocation: memory may have moved
    // since the reserve. The stop is a skip, never a failed allocation. A
    // refused RAM reserve can still leave a disk capture reserved: the floor
    // refuses that device copy too.
    if ((retain_snapshot || disk_capture) &&
        FloorRefusesSnapshotBytes(floor_bytes, snapshot_bytes)) {
      if (retain_snapshot) {
        lease.SkipSnapshot(SnapshotEventReason::kHostFloor, snapshot_bytes,
                           snapshot_tokens.size());
        retain_snapshot = false;
      }
      disk_capture.reset();
      return;
    }
    snapshot_start = std::chrono::steady_clock::now();
    try {
      // A warm prefill must await its fallback before mutating recurrent
      // state. Run that copy on this worker instead of starting a thread
      // only to join it. Post-token captures remain asynchronous.
      snapshot_future = std::async(
          wait ? std::launch::deferred : std::launch::async,
          [this, owner = runner, state, persist = bool(disk_store),
           floor = floor_bytes, bytes = snapshot_bytes, wait,
           tokens = snapshot_tokens.size()] {
            if (FloorRefusesSnapshotBytes(floor, bytes))
              return CheckedSnapshot{.snapshot = nullptr,
                                     .floor_refused = true};
            if (lease.component())
              return CheckedSnapshot{.snapshot = lease.Capture()};
            const auto started = std::chrono::steady_clock::now();
            auto checked =
                TakeSnapshotChecked(*owner, *state, floor, bytes, persist);
            core::CacheTimeline(
                "event=prompt_capture tokens=%zu bytes=%zu wait=%d ms=%.3f",
                tokens, bytes, wait ? 1 : 0,
                core::CacheTimelineSinceMs(started));
            return checked;
          });
    } catch (...) {
      disk_capture.reset();
      if (retain_snapshot)
        lease.SkipSnapshot(SnapshotEventReason::kCaptureFailure, snapshot_bytes,
                           snapshot_tokens.size());
    }
  }

  void FinishPromptSnapshot() noexcept {
    CheckedSnapshot checked;
    try {
      checked = snapshot_future.get();
    } catch (const std::exception& e) {
      // Surface the capture throw as one warn per request (the empty
      // catch used to turn it into a silent capture_failure skip).
      try {
        Logger::Warn("cache",
                     std::string("event=snapshot_capture_error tokens=") +
                         std::to_string(snapshot_tokens.size()) +
                         " what=" + e.what());
      } catch (...) {
      }
    } catch (...) {
      try {
        Logger::Warn("cache", "event=snapshot_capture_error tokens=" +
                                  std::to_string(snapshot_tokens.size()) +
                                  " what=unknown");
      } catch (...) {
      }
    }
    snapshot_metrics.snapshot_ms +=
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - snapshot_start)
            .count();
    if (checked.floor_refused) {
      disk_capture.reset();
      if (retain_snapshot) {
        lease.SkipSnapshot(SnapshotEventReason::kHostFloor, snapshot_bytes,
                           snapshot_tokens.size());
        retain_snapshot = false;
      }
      return;
    }
    prompt_snapshot = std::move(checked.snapshot);
    if (prompt_snapshot == nullptr) {
      disk_capture.reset();
      if (retain_snapshot) {
        lease.SkipSnapshot(SnapshotEventReason::kCaptureFailure, snapshot_bytes,
                           snapshot_tokens.size());
      }
      return;
    }

    if (retain_snapshot && prompt_snapshot->PayloadBytes() != snapshot_bytes) {
      lease.SkipSnapshot(SnapshotEventReason::kReservationMismatch,
                         prompt_snapshot->PayloadBytes(),
                         snapshot_tokens.size());
      retain_snapshot = false;
    }
    // Charge disk-only snapshots immediately. Holding them until commit would
    // let concurrent requests each pass the same queue-capacity preflight.
    const bool already_persisted =
        lease.restored_from_disk() &&
        lease.cached_tokens() == snapshot_tokens.size();
    if (disk_store && !already_persisted) {
      const auto started = std::chrono::steady_clock::now();
      try {
        const auto identity = InputIdentity(snapshot_tokens.size());
        snapshot_metrics.disk_queued_bytes += disk_store->SaveAsync(
            runner, snapshot_tokens, prompt_snapshot,
            {identity.begin(), identity.end()}, std::move(disk_capture));
      } catch (const std::exception& e) {
        // Earlier checkpoints may already be queued.
        if (Logger::Enabled(LogLevel::kDebug))
          Logger::Debug(
              "cache", "event=disk_save_refused what=" + std::string(e.what()));
      } catch (...) {
        // Earlier checkpoints may already be queued.
        if (Logger::Enabled(LogLevel::kDebug))
          Logger::Debug("cache", "event=disk_save_refused what=unknown");
      }
      snapshot_metrics.disk_enqueue_ms +=
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - started)
              .count();
    }
    disk_capture.reset();
    if (!retain_snapshot)
      prompt_snapshot.reset();
  }

  void FinishSnapshot() noexcept {
    if (!boundary_capture) {
      FinishPromptSnapshot();
      return;
    }
    try {
      (void)snapshot_future.get();
    } catch (...) {
      // The boundary worker handles failed capture/admission internally.
    }
    boundary_capture = false;
  }

  void CaptureBoundarySnapshot(
      std::size_t position, bool history, bool shared,
      SnapshotPurpose purpose = SnapshotPurpose::kHistory) noexcept {
    if (skip_private_copies && !shared)
      return;
    if (!overlap_snapshots) {
      // A single execution slot has no peer work to overlap with the copy.
      CaptureBoundarySnapshotNow(position, history, shared, purpose);
      return;
    }
    // The scheduler already parks leases with a pending snapshot. Reuse that
    // path so allocation, eviction and copying do not stall unrelated users.
    // Direct callers and cancellation join before touching this lease again.
    try {
      snapshot_future = std::async(
          std::launch::async, [this, position, history, shared, purpose] {
            CaptureBoundarySnapshotNow(position, history, shared, purpose);
            return CheckedSnapshot{};
          });
      boundary_capture = true;
    } catch (...) {
      // Optional caching must not fail the request if a worker cannot start.
    }
  }

  void CaptureBoundarySnapshotNow(
      std::size_t position, bool history, bool shared,
      SnapshotPurpose purpose = SnapshotPurpose::kHistory) noexcept {
    const auto started = std::chrono::steady_clock::now();
    std::size_t bytes = 0;
    bool reserved = false;
    bool failed = false;
    try {
      const auto capabilities = runner->Descriptor().capabilities;
      if (!capabilities.prefix_reuse || !capabilities.snapshot ||
          !capabilities.fork)
        return;
      const auto& state = dynamic_cast<const TextRunnerState&>(lease.state());
      if (runner->CheckpointPosition(state) != position)
        return;
      const auto prefix =
          std::span<const TextRunnerToken>(prompt).first(position);
      const auto identity = InputIdentity(position);
      bytes = lease.component() ? lease.CaptureBytes()
                                : runner->SnapshotPayloadBytes(state);
      // Intermediate copies must not displace the frontier this request
      // branched from, including its stable image/reasoning fallback.
      // Copies other requests depend on compete like continuation
      // boundaries; the rest give way under pressure.
      if (history && !lease.HasSnapshotFor(prefix))
        reserved = lease.TryReserveSnapshot(bytes, position, true, purpose);
      std::unique_ptr<ContinuationDiskStore::CaptureReservation> persistence;
      if (shared && disk_store && !disk_store->Touch(*runner, prefix, identity))
        persistence =
            disk_store->ReserveCapture(*runner, position, bytes, identity);
      if (!reserved && !persistence)
        return;
      // The floor refuses a disk-only device copy too: no Snapshot call
      // without the check directly before it.
      if ((reserved || persistence) &&
          FloorRefusesSnapshotBytes(floor_bytes, bytes)) {
        if (reserved) {
          lease.SkipSnapshot(SnapshotEventReason::kHostFloor, bytes, position);
          reserved = false;
        }
        persistence.reset();
        return;
      }
      CheckedSnapshot checked;
      if (!lease.component())
        checked = TakeSnapshotChecked(*runner, state, floor_bytes, bytes,
                                      persistence != nullptr);
      core::CacheTimeline("event=boundary_capture tokens=%zu bytes=%zu ms=%.3f",
                          position, bytes, core::CacheTimelineSinceMs(started));
      if (checked.floor_refused) {
        if (reserved) {
          lease.SkipSnapshot(SnapshotEventReason::kHostFloor, bytes, position);
          reserved = false;
        }
        persistence.reset();
        return;
      }
      std::shared_ptr<const TextRunnerSnapshot> snapshot =
          lease.component() ? lease.Capture() : std::move(checked.snapshot);
      failed = !snapshot;
      if (snapshot && reserved) {
        snapshot_metrics.snapshot_bytes += lease.PublishSnapshot(
            {prefix.begin(), prefix.end()}, snapshot, true);
        reserved = false;
      }
      // A RAM checkpoint and a learned disk boundary can coincide. Share the
      // immutable copy instead of reading the same device state twice.
      if (snapshot && persistence) {
        const auto saved = disk_store->SaveAsync(
            runner, {prefix.begin(), prefix.end()}, std::move(snapshot),
            {identity.begin(), identity.end()}, std::move(persistence),
            /*shared_prefix=*/true);
        if (saved != 0) {
          ++snapshot_metrics.shared_prefix_snapshots;
          snapshot_metrics.shared_prefix_bytes += saved;
        }
      }
    } catch (...) {
      failed = true;
    }
    if (reserved)
      lease.SkipSnapshot(SnapshotEventReason::kCaptureFailure, bytes, position);
    const auto elapsed = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - started)
                             .count();
    if (history)
      snapshot_metrics.snapshot_ms += elapsed;
    if (shared) {
      snapshot_metrics.shared_prefix_ms += elapsed;
      snapshot_metrics.shared_prefix_failures += failed;
    }
  }

  // Keeps the grid view a running pass exposes, as CaptureBoundarySnapshotNow
  // keeps a pass that ends at `position`. The view is readable only during
  // this call, so the copy reserves, captures and publishes here.
  void CaptureGridView(std::size_t position) noexcept {
    if (skip_private_copies)
      return;
    std::size_t bytes = 0;
    bool reserved = false;
    try {
      const auto prefix =
          std::span<const TextRunnerToken>(prompt).first(position);
      if (lease.HasSnapshotFor(prefix))
        return;
      bytes = lease.CaptureBytes();
      const bool shared = std::ranges::find(shared_checkpoints, position) !=
                          shared_checkpoints.end();
      if (!lease.TryReserveGridSnapshot(bytes, position,
                                        shared ? SnapshotPurpose::kBranchPoint
                                               : SnapshotPurpose::kHistory,
                                        prefix)) {
        DropInPassCapture("grid", position, "reservation");
        return;
      }
      reserved = true;
      if (FloorRefusesSnapshotBytes(floor_bytes, bytes)) {
        reserved = false;
        lease.SkipSnapshot(SnapshotEventReason::kHostFloor, bytes, position);
        DropInPassCapture("grid", position, "host_floor");
        return;
      }
      std::shared_ptr<const TextRunnerSnapshot> snapshot = lease.CaptureGrid();
      if (snapshot) {
        snapshot_metrics.snapshot_bytes += lease.PublishGridSnapshot(
            {prefix.begin(), prefix.end()}, std::move(snapshot));
        reserved = false;
      }
    } catch (...) {
      // Optional retention; the pass goes on.
    }
    if (reserved)
      lease.SkipSnapshot(SnapshotEventReason::kCaptureFailure, bytes, position);
  }

  std::shared_ptr<TextModelRunner> runner;
  std::shared_ptr<ContinuationDiskStore> disk_store;
  ServingCacheLease lease;
  std::vector<TextRunnerToken> prompt;
  std::vector<TextRunnerToken> snapshot_tokens;
  /// Ascending prefill positions to persist, all inside (cached, prompt size).
  std::vector<std::size_t> boundaries;
  /// Bounded intermediate positions retained in RAM before state advances.
  std::vector<std::size_t> checkpoints;
  /// Checkpoints shared with other requests, retained like continuations.
  std::vector<std::size_t> shared_checkpoints;
  bool boundary_capture{false};
  std::vector<TextRunnerToken> generated;
  std::size_t prefill_offset{0};
  bool decode_ready{false};
  /// The leased state's cumulative n-gram rows before this request ran.
  TextRunnerNgramRows ngram_baseline;
  // A throwing model call may have partially mutated device state. Never
  // publish that state as a live continuation, even if its position is stale.
  bool state_reusable{true};
  // The caller's cancellation poll. Checked before each prefill step, and
  // re-armed after a step that runs to completion (see Request::Prefill), so
  // a request cancelled between steps keeps the frontier it reached.
  CancellationCheck cancelled;
  bool stopped{false};
  std::function<void()> prompt_logits_hook;
  std::optional<TextDecodeSelection> pending_selection;
  sampling::SamplerState sampler;
  std::shared_ptr<const TextPromptContext> context;
  bool retain_fallback{false};
  bool overlap_snapshots{false};
  std::optional<std::size_t> floor_bytes;
  std::size_t fallback_position{0};
  /// This turn's stable boundary when the reused frontier sits before it, so
  /// the boundary is checkpointed after the frozen fallback instead of being
  /// skipped. Zero once taken, or when the two positions coincide.
  std::size_t stable_prefix_position{0};
  [[nodiscard]] std::span<const std::uint8_t> InputIdentity(
      std::size_t token_count) const {
    return context ? context->CacheIdentity(token_count)
                   : std::span<const std::uint8_t>{};
  }
  bool skip_private_copies{false};
  bool prompt_snapshot_attempted{false};
  // Canonical cache with a cut rule (see the constructor): no prompt target,
  // and every cut leaves this many rows on both sides. Zero otherwise.
  std::size_t canonical_min_pass{0};
  // A new aligned shared point eligible for a dual in-pass capture.
  std::size_t fn_shared_grid_point{0};
  std::shared_ptr<const TextRunnerSnapshot> prompt_snapshot;
  /// Dual in-pass capture: the earlier P snapshot of the
  /// pair, published first as history; refused or mismatched P captures
  /// never disturb the stable boundary above.
  std::shared_ptr<const TextRunnerSnapshot> pair_snapshot;
  std::size_t pair_bytes{0};
  std::size_t pair_position{0};
  std::vector<TextRunnerToken> pair_tokens;
  TextRunnerPool::Request::CommitMetrics snapshot_metrics;
  std::size_t snapshot_bytes{0};
  bool retain_snapshot{false};
  std::chrono::steady_clock::time_point snapshot_start;
  std::unique_ptr<ContinuationDiskStore::CaptureReservation> disk_capture;
  std::future<CheckedSnapshot> snapshot_future;
};

TextRunnerPool::Request::Request() = default;

TextRunnerPool::Request::Request(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

void TextRunnerPool::Request::CapturePromptSnapshot() {
  if (impl_)
    impl_->CapturePromptSnapshot();
}

bool TextRunnerPool::Request::PreparePromptSnapshot() {
  if (impl_)
    impl_->CapturePromptSnapshot(false);
  return !impl_ || !impl_->snapshot_future.valid();
}

bool TextRunnerPool::Request::SnapshotPending() const {
  return impl_ && impl_->snapshot_future.valid() &&
         impl_->snapshot_future.wait_for(std::chrono::seconds(0)) !=
             std::future_status::ready;
}

std::optional<TextDecodeSelection>
TextRunnerPool::Request::PreviewFirstToken() {
  if (!impl_ || !impl_->decode_ready || !impl_->generated.empty() ||
      impl_->pending_selection || impl_->stopped)
    return std::nullopt;
  auto sampler = impl_->sampler;
  return impl_->runner->PreviewFirstToken(
      dynamic_cast<TextRunnerState&>(impl_->lease.state()), sampler);
}

std::optional<TextDecodeSelection>
TextRunnerPool::Request::PreviewVerifiedNext() {
  if (!impl_ || !impl_->decode_ready || impl_->generated.empty() ||
      impl_->pending_selection || impl_->stopped ||
      impl_->sampler.config().temperature != 0.F ||
      impl_->sampler.config().constraint ||
      impl_->sampler.config().uses_random_sampling())
    return std::nullopt;
  auto sampler = impl_->sampler;
  return impl_->runner->PreviewFirstToken(
      dynamic_cast<TextRunnerState&>(impl_->lease.state()), sampler);
}

std::optional<TextDecodeSelection>
TextRunnerPool::Request::PreviewPromptLogits() {
  if (!impl_ || impl_->decode_ready || !impl_->generated.empty() ||
      impl_->pending_selection || impl_->stopped)
    return std::nullopt;
  auto sampler = impl_->sampler;
  return impl_->runner->PreviewFirstToken(
      dynamic_cast<TextRunnerState&>(impl_->lease.state()), sampler);
}

void TextRunnerPool::Request::SetPromptLogitsHook(std::function<void()> hook) {
  if (impl_)
    impl_->prompt_logits_hook = std::move(hook);
}

TextRunnerPool::Request::~Request() = default;

TextRunnerPool::Request::Request(Request&&) noexcept = default;

TextRunnerPool::Request& TextRunnerPool::Request::operator=(
    Request&&) noexcept = default;

TextRunnerPool::Request::operator bool() const noexcept {
  return impl_ != nullptr && static_cast<bool>(impl_->lease);
}

bool TextRunnerPool::Request::cache_hit() const noexcept {
  return impl_ != nullptr && impl_->lease.cache_hit();
}

std::size_t TextRunnerPool::Request::cached_prompt_tokens() const noexcept {
  return impl_ != nullptr ? impl_->lease.cached_tokens() : 0;
}

ContinuationLookup TextRunnerPool::Request::cache_lookup() const noexcept {
  return impl_ != nullptr ? impl_->lease.lookup() : ContinuationLookup{};
}

std::size_t TextRunnerPool::Request::cache_restore_bytes() const noexcept {
  return impl_ != nullptr ? impl_->lease.restored_snapshot_bytes() : 0;
}

double TextRunnerPool::Request::cache_restore_ms() const noexcept {
  return impl_ != nullptr ? impl_->lease.restore_ms() : 0.0;
}

TextRunnerNgramRows TextRunnerPool::Request::ngram_rows() const {
  if (impl_ == nullptr)
    return {};
  const auto now = impl_->runner->NgramRows(
      dynamic_cast<const TextRunnerState&>(impl_->lease.state()));
  const auto& base = impl_->ngram_baseline;
  return {now.rows - base.rows, now.dedup_rows - base.dedup_rows,
          now.cache_hits - base.cache_hits, now.disk_reads - base.disk_reads};
}

bool TextRunnerPool::Request::loop_guard_fired() const noexcept {
  return impl_ != nullptr && impl_->sampler.LoopGuardFired();
}

std::uint32_t TextRunnerPool::Request::loop_guard_period() const noexcept {
  return impl_ != nullptr ? impl_->sampler.LoopGuardPeriod() : 0;
}

std::uint32_t TextRunnerPool::Request::loop_guard_repeats() const noexcept {
  return impl_ != nullptr ? impl_->sampler.LoopGuardRepeats() : 0;
}

std::size_t TextRunnerPool::Request::loop_guard_reasoning_tokens()
    const noexcept {
  return impl_ != nullptr ? impl_->sampler.LoopGuardReasoningTokens() : 0;
}

bool TextRunnerPool::Request::cache_disk_hit() const noexcept {
  return impl_ != nullptr && impl_->lease.restored_from_disk();
}

std::optional<ComponentCacheMetrics>
TextRunnerPool::Request::component_cache_metrics() const {
  auto report = impl_ ? impl_->lease.Metrics() : std::nullopt;
  if (report)
    report->prefilled = impl_->prefill_offset - impl_->lease.cached_tokens();
  return report;
}

std::size_t TextRunnerPool::Request::prompt_tokens() const noexcept {
  return impl_ != nullptr ? impl_->prompt.size() : 0;
}

bool TextRunnerPool::Request::prefill_complete() const noexcept {
  return impl_ != nullptr && impl_->decode_ready;
}

std::span<const TextRunnerToken> TextRunnerPool::Request::prompt()
    const noexcept {
  return impl_ != nullptr ? std::span<const TextRunnerToken>(impl_->prompt)
                          : std::span<const TextRunnerToken>{};
}

std::size_t TextRunnerPool::Request::prefill_position() const noexcept {
  return impl_ != nullptr ? impl_->prefill_offset : 0;
}

std::span<const std::uint8_t> TextRunnerPool::Request::input_identity(
    std::size_t token_count) const {
  return impl_ != nullptr ? impl_->InputIdentity(token_count)
                          : std::span<const std::uint8_t>{};
}

std::size_t TextRunnerPool::Request::ShareCheckpoint(
    std::size_t common_tokens) {
  if (!*this || impl_->decode_ready || impl_->stopped)
    return 0;
  const auto capabilities = impl_->runner->Descriptor().capabilities;
  if (!capabilities.incremental_prefill || !capabilities.prefix_reuse ||
      !capabilities.snapshot || !capabilities.fork)
    return 0;
  // The complete prompt is retained only after decoding starts; share the
  // last prefill position instead so peers can start sooner.
  auto target = std::min(common_tokens, impl_->prompt.size() - 1);
  const auto offset = impl_->prefill_offset;
  if (const std::size_t rows = impl_->canonical_min_pass; rows != 0) {
    // Only an allowed cut: a multiple of 64 rows with `rows` on both sides.
    if (impl_->prompt.size() < rows)
      return 0;
    target = std::min(target, impl_->prompt.size() - rows) / 64 * 64;
    if (target < offset + rows)
      return 0;
  }
  if (target <= offset)
    return 0;
  // Prefill already publishes the fallback, this turn's stable boundary and
  // intermediate checkpoints before advancing past them.
  std::size_t planned = 0;
  const auto consider = [&](std::size_t position) {
    if (position > offset && position <= target && position > planned)
      planned = position;
  };
  if (impl_->snapshot_tokens.size() < impl_->prompt.size())
    consider(impl_->snapshot_tokens.size());
  consider(impl_->stable_prefix_position);
  for (const auto position : impl_->checkpoints)
    consider(position);
  auto& checkpoints = impl_->checkpoints;
  const bool near_plan =
      planned != 0 && target - planned <= kSharedCheckpointSlack;
  // A runner whose prefill rounding depends on the pass shape is cut only on
  // its own plan: a peer or a store entry never adds a row.
  if (capabilities.deterministic_prefill_cuts && !near_plan)
    return 0;
  const auto position = near_plan ? planned : target;
  if (position == target && !std::ranges::binary_search(checkpoints, target))
    checkpoints.insert(std::ranges::upper_bound(checkpoints, target), target);
  // Prompt snapshots are retained as continuation boundaries already.
  if (std::ranges::binary_search(checkpoints, position))
    impl_->shared_checkpoints.push_back(position);
  return position;
}

void TextRunnerPool::Request::PrepareBatchExecution() {
  if (!*this) {
    throw std::logic_error("text runner request is empty");
  }
  impl_->runner->PrepareBatchExecution(
      dynamic_cast<TextRunnerState&>(impl_->lease.state()));
}

TextPrefillStep TextRunnerPool::Request::Prefill(std::size_t max_input_tokens) {
  if (!*this) {
    throw std::logic_error("text runner request is empty");
  }
  if (impl_->pending_selection.has_value()) {
    throw std::logic_error(
        "text runner cannot prefill with a pending decode token");
  }
  if (impl_->stopped) {
    throw std::logic_error("text runner request already stopped");
  }
  if (impl_->decode_ready) {
    return {
        .consumed_tokens = 0,
        .decode_ready = true,
    };
  }
  if (max_input_tokens == 0) {
    throw std::invalid_argument(
        "text runner prefill budget must be at least one token");
  }

  // Stop exactly on the next shared-prefix boundary so it can be persisted.
  // Direct callers join any capture before mutating its borrowed state.
  const auto timeline_join = std::chrono::steady_clock::now();
  impl_->CapturePromptSnapshot();
  core::CacheTimeline("event=prefill_join offset=%zu ms=%.3f",
                      impl_->prefill_offset,
                      core::CacheTimelineSinceMs(timeline_join));
  const auto snapshot_position = impl_->snapshot_tokens.size();
  while (!impl_->boundaries.empty() &&
         impl_->boundaries.front() <= impl_->prefill_offset) {
    impl_->boundaries.erase(impl_->boundaries.begin());
  }
  if (!impl_->boundaries.empty()) {
    max_input_tokens = std::min(
        max_input_tokens, impl_->boundaries.front() - impl_->prefill_offset);
  }
  while (!impl_->checkpoints.empty() &&
         impl_->checkpoints.front() <= impl_->prefill_offset)
    impl_->checkpoints.erase(impl_->checkpoints.begin());
  auto& state = dynamic_cast<TextRunnerState&>(impl_->lease.state());
  // The request's full templated prompt length, before any pass: a passless
  // request (identical prompt served from cache) keeps the previous value.
  state.SetRequestPromptTokens(impl_->prompt.size());
  // This request's sampler is fixed for its lifetime; tell the runner before
  // any prompt pass so a drafter this request can never use stays untouched.
  impl_->runner->SetPrefillSampling(state, impl_->sampler.config());
  // Dual in-pass capture: after `snapshot_position`,
  // compute P = SuperrocTailPoint(prompt, SUPERROC_TAIL_CAPTURE, offset, S).
  // A claimed pair removes the P split point before the truncation below so
  // the pass can reach S; when the stable boundary is then not reserved,
  // the split point is restored below and today's behaviour is kept.
  bool pair_in_pass = false;
  bool pair_erased = false;
  std::optional<std::size_t> pair_point;
  const bool pair_eligible =
      !impl_->disk_store && !impl_->prompt_snapshot_attempted &&
      impl_->prefill_offset < snapshot_position &&
      snapshot_position < impl_->prompt.size() && impl_->lease.component() &&
      impl_->runner->Descriptor().capabilities.in_pass_checkpoint;
  // The 512-token rule of the tail point counts from the frontier this
  // request reused, as the plan in the constructor does, not from this
  // step's offset: a short last step keeps P and S in one pass. A step that
  // already starts at or past P has no pair; the runner checks the rest of
  // P's position against the step itself.
  if (pair_eligible) {
    pair_point =
        SuperrocTailPoint(impl_->prompt.size(), SuperrocTailCaptureTokens(),
                          impl_->lease.cached_tokens(), snapshot_position);
    if (pair_point && *pair_point <= impl_->prefill_offset)
      pair_point.reset();
  }
  if (pair_eligible && !pair_point &&
      impl_->fn_shared_grid_point > impl_->prefill_offset &&
      impl_->prompt.size() - impl_->fn_shared_grid_point <= 256 &&
      std::ranges::binary_search(impl_->checkpoints,
                                 impl_->fn_shared_grid_point))
    pair_point = impl_->fn_shared_grid_point;
  // Grid in-pass captures: the planned grid rows this step covers are frozen
  // inside its pass instead of ending one each, so a prompt runs as few,
  // full passes. The rows and the snapshots are the plan's own; only where a
  // pass ends changes. The late point and the stable boundary keep their
  // in-pass pair below. A row the runner refuses stays a cut, and so does
  // every one after it in this step.
  std::vector<std::size_t> grid_views;
  if (impl_->runner->Descriptor().capabilities.in_pass_grid &&
      impl_->lease.component() && impl_->canonical_min_pass == 0 &&
      !impl_->disk_store && impl_->boundaries.empty() &&
      !impl_->checkpoints.empty()) {
    std::vector<std::size_t> points;
    for (const auto point : impl_->checkpoints) {
      // A stable boundary ahead of the grid ends the pass before it.
      if (point == pair_point || (impl_->prefill_offset < snapshot_position &&
                                  point >= snapshot_position))
        break;
      points.push_back(point);
    }
    const auto claim = impl_->runner->PrefillCheckpointGrid(
        state, impl_->prompt, impl_->prefill_offset, max_input_tokens, points);
    if (claim.views > points.size())
      throw std::logic_error("text runner claimed unplanned grid rows");
    if (claim.views != 0) {
      const auto end = static_cast<std::ptrdiff_t>(claim.views);
      grid_views.assign(points.begin(), points.begin() + end);
      impl_->checkpoints.erase(impl_->checkpoints.begin(),
                               impl_->checkpoints.begin() + end);
      max_input_tokens = std::min(max_input_tokens, claim.rows);
    }
  }
  if (pair_point) {
    std::vector<std::size_t> others = impl_->checkpoints;
    (void)std::erase(others, *pair_point);
    const std::size_t budget =
        others.empty() ? max_input_tokens
                       : std::min(max_input_tokens,
                                  others.front() - impl_->prefill_offset);
    if (impl_->runner->PrefillCheckpointPairBytes(
            state, impl_->prompt, impl_->prefill_offset, budget, *pair_point,
            snapshot_position))
      pair_erased = std::erase(impl_->checkpoints, *pair_point) > 0;
  }
  // Canonical restore point: when it is the only planned cut left and this
  // step covers the rest of the prompt, freeze it inside the pass instead
  // of ending a pass there. The last 16-79 rows prefill with the rest of the
  // prompt as one pass. A runner that refuses keeps the split capture at
  // the cut. Once the runner accepts, the pass runs through the boundary
  // whether the copy is kept or not: a stored boundary or a refused
  // reservation only skips the copy, so the pass shape never depends on
  // the store or on free memory.
  bool boundary_in_pass = false;
  bool boundary_keep = false;
  std::size_t boundary_position = 0;
  std::optional<std::size_t> boundary_bytes;
  std::vector<TextRunnerToken> boundary_tokens;
  if (impl_->canonical_min_pass != 0 && !impl_->disk_store &&
      impl_->lease.component() && impl_->boundaries.empty() &&
      impl_->checkpoints.size() == 1 &&
      impl_->prefill_offset < impl_->checkpoints.front() &&
      impl_->checkpoints.front() % 64 == 0 &&
      impl_->checkpoints.front() - impl_->prefill_offset >=
          impl_->canonical_min_pass &&
      impl_->prompt.size() - impl_->checkpoints.front() >=
          impl_->canonical_min_pass &&
      max_input_tokens >= impl_->prompt.size() - impl_->prefill_offset) {
    const std::size_t position = impl_->checkpoints.front();
    const auto bytes = impl_->runner->PrefillCheckpointBoundaryBytes(
        state, impl_->prompt, impl_->prefill_offset, max_input_tokens,
        position);
    const auto prefix =
        std::span<const TextRunnerToken>(impl_->prompt).first(position);
    if (bytes) {
      boundary_in_pass = true;
      boundary_position = position;
      impl_->checkpoints.clear();
    }
    // Already stored: copy nothing.
    if (bytes && !impl_->lease.HasSnapshotFor(prefix)) {
      // The plan's own byte math is authoritative, exactly as a dual
      // capture's P: the runner's claim only gates support.
      const std::size_t proposed = impl_->lease.CaptureBytes(position);
      if (FloorRefusesSnapshotBytes(impl_->floor_bytes, proposed)) {
        impl_->lease.SkipSnapshot(SnapshotEventReason::kHostFloor, proposed,
                                  position);
        impl_->DropInPassCapture("boundary", position, "host_floor");
      } else if (impl_->lease.TryReserveSnapshot(
                     proposed, position, true,
                     // Peers restore a shared boundary, as at a split cut.
                     std::ranges::find(impl_->shared_checkpoints, position) !=
                             impl_->shared_checkpoints.end()
                         ? SnapshotPurpose::kBranchPoint
                         : SnapshotPurpose::kHistory,
                     prefix)) {
        boundary_keep = true;
        boundary_bytes = proposed;
        boundary_tokens.assign(prefix.begin(), prefix.end());
      } else {
        impl_->DropInPassCapture("boundary", position, "reservation");
      }
    }
  }
  if (const std::size_t rows = impl_->canonical_min_pass; rows != 0) {
    // A step budget cuts the prompt too. The step ends on the last multiple
    // of 64 rows the budget reaches that leaves `rows` on both sides; a
    // budget too small for that is exceeded up to the first such cut, or to
    // the next planned cut or the prompt end when none lies before it.
    const std::size_t offset = impl_->prefill_offset;
    const std::size_t target = impl_->checkpoints.empty()
                                   ? impl_->prompt.size()
                                   : impl_->checkpoints.front();
    if (max_input_tokens < target - offset) {
      std::size_t cut = (offset + max_input_tokens) / 64 * 64;
      if (cut < offset + rows)
        cut = (offset + rows + 63) / 64 * 64;
      while (cut < target && target - cut < rows && cut >= offset + rows + 64)
        cut -= 64;
      if (cut >= target || target - cut < rows)
        cut = target;
      max_input_tokens = cut - offset;
    }
  }
  const std::size_t budget_before_checkpoints = max_input_tokens;
  if (!impl_->checkpoints.empty())
    max_input_tokens = std::min(
        max_input_tokens, impl_->checkpoints.front() - impl_->prefill_offset);

  // The runner's claim (a function of the prompt, the offset and the step
  // budget) decides the pass shape; the reservations below decide only
  // whether each copy is kept. A refused one is dropped and counted, and
  // the pass still runs through its row.
  bool in_pass = false;
  bool stable_keep = false;
  bool pair_keep = false;
  if (!impl_->disk_store && !impl_->prompt_snapshot_attempted &&
      impl_->prefill_offset < snapshot_position &&
      snapshot_position < impl_->prompt.size() &&
      impl_->runner->Descriptor().capabilities.in_pass_checkpoint) {
    auto bytes = impl_->runner->PrefillCheckpointBytes(
        state, impl_->prompt, impl_->prefill_offset, max_input_tokens,
        snapshot_position);
    if (bytes) {
      in_pass = true;
      if (impl_->lease.component())
        bytes = impl_->lease.CaptureBytes(snapshot_position);
      stable_keep = !impl_->skip_private_copies &&
                    impl_->lease.TryReserveSnapshot(
                        *bytes, snapshot_position,
                        impl_->retain_fallback && impl_->fallback_position == 0,
                        SnapshotPurpose::kContinuation, impl_->snapshot_tokens);
      const char* dropped = stable_keep ? nullptr : "reservation";
      if (stable_keep &&
          FloorRefusesSnapshotBytes(impl_->floor_bytes, *bytes)) {
        impl_->lease.SkipSnapshot(SnapshotEventReason::kHostFloor, *bytes,
                                  snapshot_position);
        stable_keep = false;
        dropped = "host_floor";
      }
      // This pass handles the stable boundary whether or not it keeps it.
      impl_->prompt_snapshot_attempted = true;
      impl_->retain_snapshot = stable_keep;
      if (stable_keep)
        impl_->snapshot_bytes = *bytes;
      else if (!impl_->skip_private_copies)
        impl_->DropInPassCapture("stable", snapshot_position, dropped);
      if (pair_point && pair_erased) {
        // Reserve order: S above, then P. P is reserved only beside a kept
        // S; a dropped P leaves the stable boundary exactly as kept. A
        // reserved P publishes as history.
        pair_in_pass = true;
        impl_->pair_position = *pair_point;
        const std::size_t bytes_first =
            stable_keep ? impl_->lease.CaptureBytes(*pair_point) : 0;
        if (!stable_keep) {
          impl_->DropInPassCapture("pair", *pair_point, "stable_dropped");
        } else if (FloorRefusesSnapshotBytes(impl_->floor_bytes, bytes_first)) {
          impl_->lease.SkipSnapshot(SnapshotEventReason::kHostFloor,
                                    bytes_first, *pair_point);
          impl_->DropInPassCapture("pair", *pair_point, "host_floor");
        } else if (impl_->lease.TryReserveSecondSnapshot(
                       bytes_first, *pair_point, SnapshotPurpose::kHistory,
                       std::span<const TextRunnerToken>(impl_->prompt)
                           .first(*pair_point))) {
          pair_keep = true;
          impl_->pair_bytes = bytes_first;
          impl_->pair_tokens.assign(impl_->prompt.begin(),
                                    impl_->prompt.begin() + *pair_point);
        } else {
          impl_->DropInPassCapture("pair", *pair_point, "reservation");
        }
      }
    }
  }
  if (pair_erased && !in_pass) {
    // The claimed pair never reserved its stable boundary; put the split
    // point back and keep today's split capture at P.
    impl_->checkpoints.push_back(*pair_point);
    std::ranges::sort(impl_->checkpoints);
    max_input_tokens =
        std::min(budget_before_checkpoints,
                 impl_->checkpoints.front() - impl_->prefill_offset);
  }
  if (!in_pass && impl_->prefill_offset < snapshot_position)
    max_input_tokens =
        std::min(max_input_tokens, snapshot_position - impl_->prefill_offset);

  const std::size_t remaining = impl_->prompt.size() - impl_->prefill_offset;
  if (impl_->cancelled && impl_->cancelled())
    throw std::runtime_error("generation cancelled");
  impl_->state_reusable = false;
  // Complete the model frontier at the cache boundary, including logits and
  // draft catch-up. Its snapshot can then be restored independently.
  auto frontier = !in_pass && impl_->prefill_offset < snapshot_position
                      ? snapshot_position
                      : impl_->prompt.size();
  if (!impl_->checkpoints.empty())
    frontier = std::min(frontier, impl_->checkpoints.front());
  if (!impl_->boundaries.empty())
    frontier = std::min(frontier, impl_->boundaries.front());
  // A grid step that stops before every remaining cut is followed by another
  // step that covers them: show the runner the prompt it reads next.
  if (!grid_views.empty() &&
      impl_->prefill_offset + max_input_tokens < frontier)
    frontier = impl_->prompt.size();
  const auto model_prompt =
      std::span<const TextRunnerToken>(impl_->prompt).first(frontier);
  std::unique_ptr<TextRunnerSnapshot> captured;
  std::unique_ptr<TextRunnerSnapshot> captured_pair;
  std::unique_ptr<TextRunnerSnapshot> captured_boundary;
  const std::function<std::unique_ptr<TextRunnerSnapshot>()> capture =
      in_pass && impl_->lease.component()
          ? std::function<std::unique_ptr<TextRunnerSnapshot>()>(
                [&]() -> std::unique_ptr<TextRunnerSnapshot> {
                  if (!stable_keep)
                    return nullptr;
                  return impl_->lease.Capture();
                })
          : std::function<std::unique_ptr<TextRunnerSnapshot>()>{};
  const std::function<std::unique_ptr<TextRunnerSnapshot>()> capture_boundary =
      boundary_in_pass ? std::function<std::unique_ptr<TextRunnerSnapshot>()>(
                             [&]() -> std::unique_ptr<TextRunnerSnapshot> {
                               if (!boundary_keep)
                                 return nullptr;
                               return impl_->lease.Capture();
                             })
                       : std::function<std::unique_ptr<TextRunnerSnapshot>()>{};
  const std::function<std::unique_ptr<TextRunnerSnapshot>(std::size_t)>
      capture_pair =
          pair_in_pass
              ? std::function<std::unique_ptr<TextRunnerSnapshot>(std::size_t)>(
                    [&](std::size_t boundary)
                        -> std::unique_ptr<TextRunnerSnapshot> {
                      if (boundary == impl_->pair_position)
                        return pair_keep ? impl_->lease.CaptureSecond()
                                         : nullptr;
                      return stable_keep ? impl_->lease.Capture() : nullptr;
                    })
              : std::function<std::unique_ptr<TextRunnerSnapshot>(
                    std::size_t)>{};
  // A cancellation observed inside a step abandons it half-fed, which loses
  // the whole conversation. Let a step run to completion instead, and honour
  // the cancellation at the next step boundary where Cancel keeps the prefix.
  const bool finish_step =
      impl_->runner->Descriptor().capabilities.partial_prefill_retention &&
      impl_->cancelled;
  struct Rearm {
    TextRunnerState* state;
    const CancellationCheck* check;
    ~Rearm() {
      if (state != nullptr)
        state->SetCancellationCheck(*check);
    }
  } rearm{finish_step ? &state : nullptr, &impl_->cancelled};
  if (finish_step)
    state.SetCancellationCheck({});
  // Fallback captures and admission must finish before pinning starts. The
  // chunk's GPU work can overlap preparation; cached decode never calls it.
  impl_->lease.PreparePrefill(std::min(remaining, max_input_tokens));
  // The following step starts at this frontier and stops at the next one, so
  // a runner may read its inputs during this step.
  auto lookahead_end = impl_->prompt.size();
  for (const auto point : impl_->checkpoints)
    if (point > frontier)
      lookahead_end = std::min(lookahead_end, point);
  for (const auto point : impl_->boundaries)
    if (point > frontier)
      lookahead_end = std::min(lookahead_end, point);
  if (snapshot_position > frontier)
    lookahead_end = std::min(lookahead_end, snapshot_position);
  struct ClearLookahead {
    TextRunnerState& state;
    ~ClearLookahead() {
      state.SetPrefillLookahead({});
      state.SetPromptLogitsHook(nullptr);
    }
  } clear_lookahead{state};
  state.SetPromptLogitsHook(
      frontier == impl_->prompt.size() ? &impl_->prompt_logits_hook : nullptr);
  state.SetPrefillLookahead(std::span<const TextRunnerToken>(impl_->prompt)
                                .subspan(frontier, lookahead_end - frontier));
  const auto timeline_step = std::chrono::steady_clock::now();
  const std::size_t step_start = impl_->prefill_offset;
  auto step =
      !grid_views.empty()
          ? impl_->runner->PrefillThroughGrid(
                state, model_prompt, impl_->prefill_offset, max_input_tokens,
                grid_views, pair_in_pass ? impl_->pair_position : 0,
                in_pass ? snapshot_position : 0,
                [&](std::size_t at) {
                  if (in_pass && at == snapshot_position)
                    captured = capture();
                  else if (pair_in_pass && at == impl_->pair_position)
                    captured_pair = capture_pair(at);
                  else
                    impl_->CaptureGridView(at);
                })
      : boundary_in_pass
          ? impl_->runner->PrefillThroughBoundary(
                state, model_prompt, impl_->prefill_offset, max_input_tokens,
                boundary_position, &captured_boundary, capture_boundary)
      : pair_in_pass
          ? impl_->runner->PrefillThroughPair(
                state, model_prompt, impl_->prefill_offset, max_input_tokens,
                impl_->pair_position, snapshot_position, &captured_pair,
                &captured, capture_pair)
      : in_pass
          ? impl_->runner->PrefillThrough(
                state, model_prompt, impl_->prefill_offset, max_input_tokens,
                snapshot_position,
                stable_keep || impl_->lease.component() ? &captured : nullptr,
                capture)
          : impl_->runner->Prefill(state, model_prompt, impl_->prefill_offset,
                                   max_input_tokens);
  core::CacheTimeline(
      "event=prefill_step offset=%zu consumed=%zu in_pass=%d prompt=%zu "
      "ms=%.3f",
      impl_->prefill_offset, step.consumed_tokens, in_pass ? 1 : 0,
      impl_->prompt.size(), core::CacheTimelineSinceMs(timeline_step));
  if (impl_->runner->Descriptor().capabilities.in_pass_grid &&
      Logger::Enabled(LogLevel::kDebug)) {
    // One line per prompt step: the rows it covered and the views it held.
    std::string views;
    for (const auto view : grid_views)
      views += (views.empty() ? "" : ",") + std::to_string(view);
    Logger::Debug(
        "cache",
        "event=prefill_step start=" + std::to_string(step_start) +
            " end=" + std::to_string(step_start + step.consumed_tokens) +
            " grid_views=" + views +
            " in_pass=" + std::to_string(in_pass + pair_in_pass));
  }
  const std::size_t maximum_consumed = std::min(remaining, max_input_tokens);
  if (step.consumed_tokens == 0 || step.consumed_tokens > maximum_consumed) {
    throw std::runtime_error(
        "text runner returned an invalid prefill token count");
  }

  impl_->prefill_offset += step.consumed_tokens;
  const bool reached_frontier = impl_->prefill_offset == impl_->prompt.size();
  if (step.decode_ready != (impl_->prefill_offset == model_prompt.size())) {
    throw std::runtime_error(
        "text runner returned an inconsistent prefill boundary");
  }
  impl_->decode_ready = reached_frontier;
  step.decode_ready = reached_frontier;
  impl_->state_reusable = true;
  if (in_pass) {
    impl_->snapshot_metrics.snapshot_ms += step.checkpoint_ms;
    // A dual capture's S payload shares the chunks P just committed, so it
    // legitimately lands below its reserved budget (and so do both after a
    // grid view of the same pass);
    // anything costlier than the reservation is still a mismatch. The
    // single-capture path keeps today's exact equality.
    const bool payload_over_budget =
        captured && captured->PayloadBytes() > impl_->snapshot_bytes;
    if (!stable_keep) {
      // Dropped before the pass: nothing was reserved or copied.
    } else if (!captured || impl_->prefill_offset <= snapshot_position ||
               payload_over_budget ||
               (!pair_keep && grid_views.empty() && captured &&
                captured->PayloadBytes() != impl_->snapshot_bytes)) {
      impl_->lease.SkipSnapshot(SnapshotEventReason::kReservationMismatch,
                                captured ? captured->PayloadBytes() : 0,
                                snapshot_position);
      impl_->retain_snapshot = false;
    } else {
      impl_->prompt_snapshot = std::move(captured);
    }
    if (!pair_keep) {
      // A dropped P was neither reserved nor copied.
    } else if (pair_in_pass &&
               (!captured_pair ||
                impl_->prefill_offset <= impl_->pair_position ||
                (grid_views.empty()
                     ? captured_pair->PayloadBytes() != impl_->pair_bytes
                     : captured_pair->PayloadBytes() > impl_->pair_bytes))) {
      // A mismatched P skips only the P snapshot.
      impl_->lease.SkipSnapshot(
          SnapshotEventReason::kReservationMismatch,
          captured_pair ? captured_pair->PayloadBytes() : 0,
          impl_->pair_position);
    } else {
      impl_->pair_snapshot = std::move(captured_pair);
    }
    impl_->AdvancePromptTarget();
  }
  if (!in_pass && !grid_views.empty())
    impl_->snapshot_metrics.snapshot_ms += step.checkpoint_ms;
  if (boundary_in_pass && boundary_keep) {
    // The canonical boundary checkpoint publishes like a captured cut;
    // canonical mode never advances a prompt target, so this is the only
    // publication of the in-pass view.
    impl_->snapshot_metrics.snapshot_ms += step.checkpoint_ms;
    if (!captured_boundary || impl_->prefill_offset <= boundary_position ||
        captured_boundary->PayloadBytes() != *boundary_bytes) {
      impl_->lease.SkipSnapshot(
          SnapshotEventReason::kReservationMismatch,
          captured_boundary ? captured_boundary->PayloadBytes() : 0,
          boundary_position);
    } else {
      try {
        impl_->snapshot_metrics.snapshot_bytes += impl_->lease.PublishSnapshot(
            std::move(boundary_tokens), std::move(captured_boundary), true);
      } catch (...) {
        impl_->lease.SkipSnapshot(SnapshotEventReason::kCaptureFailure,
                                  *boundary_bytes, boundary_position);
      }
    }
  }
  if (!reached_frontier && impl_->prefill_offset == snapshot_position)
    impl_->CapturePromptSnapshot(false);
  const bool history = !impl_->checkpoints.empty() &&
                       impl_->checkpoints.front() == impl_->prefill_offset;
  const bool shared = !impl_->boundaries.empty() &&
                      impl_->boundaries.front() == impl_->prefill_offset;
  if (history)
    impl_->checkpoints.erase(impl_->checkpoints.begin());
  if (shared)
    impl_->boundaries.erase(impl_->boundaries.begin());
  // A prompt/fallback capture also persists this boundary. Do not start a
  // second worker over the same state or replace its pending result.
  const bool shared_with_peers =
      history &&
      std::ranges::find(impl_->shared_checkpoints, impl_->prefill_offset) !=
          impl_->shared_checkpoints.end();
  if ((history || shared) && impl_->prefill_offset != snapshot_position)
    impl_->CaptureBoundarySnapshot(impl_->prefill_offset, history, shared,
                                   shared_with_peers
                                       ? SnapshotPurpose::kBranchPoint
                                       : SnapshotPurpose::kHistory);
  return step;
}

TextDecodeSelection TextRunnerPool::Request::SelectNext() {
  if (!*this) {
    throw std::logic_error("text runner request is empty");
  }
  if (!impl_->decode_ready) {
    throw std::logic_error(
        "text runner cannot decode before prefill completes");
  }
  if (impl_->pending_selection.has_value()) {
    throw std::logic_error(
        "text runner decode token must be advanced before selecting another");
  }
  if (impl_->stopped) {
    throw std::logic_error("text runner request already stopped");
  }

  impl_->state_reusable = false;
  auto selection = impl_->runner->SelectNext(
      dynamic_cast<TextRunnerState&>(impl_->lease.state()), impl_->sampler);
  impl_->state_reusable = true;
  if (selection.stop) {
    impl_->stopped = true;
    return selection;
  }
  impl_->sampler.Accept(selection.token);
  impl_->generated.push_back(selection.token);
  impl_->pending_selection = selection;
  return selection;
}

void TextRunnerPool::Request::Advance() {
  if (!*this) {
    throw std::logic_error("text runner request is empty");
  }
  if (!impl_->pending_selection.has_value()) {
    throw std::logic_error(
        "text runner request has no selected token to advance");
  }
  impl_->CapturePromptSnapshot();
  impl_->state_reusable = false;
  impl_->runner->Advance(dynamic_cast<TextRunnerState&>(impl_->lease.state()),
                         impl_->pending_selection->token);
  impl_->pending_selection.reset();
  impl_->state_reusable = true;
}

TextDecodeStep TextRunnerPool::Request::DecodeStep(std::size_t max_tokens) {
  if (!*this) {
    throw std::logic_error("text runner request is empty");
  }
  if (!impl_->decode_ready) {
    throw std::logic_error(
        "text runner cannot decode before prefill completes");
  }
  if (impl_->pending_selection.has_value()) {
    throw std::logic_error(
        "text runner cannot decode a step with a pending token");
  }
  if (impl_->stopped) {
    throw std::logic_error("text runner request already stopped");
  }
  if (max_tokens == 0) {
    throw std::invalid_argument(
        "text runner decode step budget must be at least one token");
  }

  impl_->CapturePromptSnapshot();
  impl_->state_reusable = false;
  auto step = impl_->runner->DecodeStep(
      dynamic_cast<TextRunnerState&>(impl_->lease.state()), max_tokens,
      impl_->sampler);
  if (step.selections.size() > max_tokens ||
      (step.selections.empty() && !step.stop)) {
    throw std::runtime_error("text runner returned an invalid decode step");
  }
  for (const auto& selection : step.selections) {
    if (selection.stop) {
      throw std::runtime_error(
          "text runner decode step contains an embedded stop selection");
    }
    impl_->sampler.Accept(selection.token);
    impl_->generated.push_back(selection.token);
  }
  impl_->stopped = step.stop;
  impl_->state_reusable = true;
  return step;
}

TextRunnerPool::Request::CommitMetrics TextRunnerPool::Request::Commit() {
  if (!*this) {
    throw std::logic_error("text runner request is empty");
  }
  if (!impl_->decode_ready) {
    throw std::logic_error(
        "text runner cannot commit before prefill completes");
  }
  if (impl_->pending_selection.has_value()) {
    if (impl_->runner->Descriptor().capabilities.final_token_advance_required) {
      throw std::logic_error(
          "text runner cannot commit an unadvanced decode token");
    }
    impl_->pending_selection.reset();
  }

  impl_->CapturePromptSnapshot();
  auto& state = dynamic_cast<TextRunnerState&>(impl_->lease.state());
  state.SetCancellationCheck({});
  if (!impl_->runner->Descriptor().capabilities.prefix_reuse) {
    impl_->lease.Invalidate();
    impl_.reset();
    return {};
  }
  const auto capabilities = impl_->runner->Descriptor().capabilities;
  std::vector<ContinuationToken> checkpoint = impl_->prompt;
  checkpoint.insert(checkpoint.end(), impl_->generated.begin(),
                    impl_->generated.end());
  const std::size_t position = impl_->runner->CheckpointPosition(state);
  if (position < impl_->lease.cached_tokens() || position > checkpoint.size()) {
    throw std::runtime_error(
        "text runner checkpoint is outside executed token history: position=" +
        std::to_string(position) +
        " cached=" + std::to_string(impl_->lease.cached_tokens()) +
        " prompt=" + std::to_string(impl_->prompt.size()) +
        " generated=" + std::to_string(impl_->generated.size()));
  }
  checkpoint.resize(position);
  if (capabilities.snapshot && capabilities.fork) {
    // Canonical cache: the state after this reply came from the decode path,
    // and a later request must not continue from it. Only the prompt
    // checkpoints stay published, so the next request restores one and reads
    // this reply's tokens through the prompt path with its own new tokens.
    // A message history then holds the same model state whether it was served
    // turn by turn or read in one request. A runner without snapshots has no
    // prompt checkpoint to go back to and keeps its frontier (below).
    if (SuperrocCanonicalCache())
      checkpoint.clear();
    CommitMetrics metrics = impl_->snapshot_metrics;
    metrics.snapshot_bytes += impl_->lease.Commit(
        std::move(impl_->snapshot_tokens), std::move(impl_->prompt_snapshot),
        std::move(checkpoint));
    metrics.component_cache = component_cache_metrics();
    if (metrics.component_cache) {
      metrics.disk_queued_bytes = metrics.component_cache->disk_queued_bytes;
      metrics.disk_enqueue_ms = metrics.component_cache->disk_enqueue_ms;
    }
    impl_.reset();
    return metrics;
  }

  std::unique_ptr<TextRunnerSnapshot> snapshot;
  CommitMetrics metrics;
  metrics.snapshot_bytes =
      impl_->lease.Commit(std::move(checkpoint), std::move(snapshot));
  impl_.reset();
  return metrics;
}

TextRunnerPool::Request::CommitMetrics
TextRunnerPool::Request::Cancel() noexcept {
  if (!*this)
    return {};
  try {
    // Join only an existing capture; cancellation must not start a new copy
    // or execute the pending selected token merely to retain the session.
    if (impl_->snapshot_future.valid())
      impl_->FinishSnapshot();
    auto& state = dynamic_cast<TextRunnerState&>(impl_->lease.state());
    state.SetCancellationCheck({});
    const auto capabilities = impl_->runner->Descriptor().capabilities;
    if (!capabilities.prefix_reuse) {
      Invalidate();
      return {};
    }
    std::vector<ContinuationToken> checkpoint;
    if (impl_->state_reusable &&
        (impl_->decode_ready ||
         impl_->prefill_offset == impl_->snapshot_tokens.size() ||
         impl_->prefill_offset == impl_->fallback_position ||
         (capabilities.partial_prefill_retention &&
          impl_->prefill_offset > impl_->lease.cached_tokens()))) {
      if (impl_->decode_ready)
        impl_->runner->PrepareCancellation(state);
      checkpoint.assign(impl_->prompt.begin(),
                        impl_->prompt.begin() + impl_->prefill_offset);
      if (impl_->decode_ready)
        checkpoint.insert(checkpoint.end(), impl_->generated.begin(),
                          impl_->generated.end());
      const auto position = impl_->runner->CheckpointPosition(state);
      if (position < impl_->lease.cached_tokens() ||
          position > checkpoint.size())
        throw std::runtime_error(
            "cancelled checkpoint is outside completed work");
      checkpoint.resize(position);
    } else {
      state.Invalidate();
    }
    CommitMetrics metrics = impl_->snapshot_metrics;
    if (capabilities.snapshot && capabilities.fork) {
      // Canonical cache: tokens generated before the cancellation are decode
      // path state too (see Commit). A cancelled prompt pass keeps its
      // completed rows, unless the runner has a cut rule: a later prompt
      // could reuse a part of them that ends between two allowed cuts, so
      // only the checkpoints taken on the way stay.
      if (SuperrocCanonicalCache() &&
          (impl_->decode_ready || impl_->canonical_min_pass != 0))
        checkpoint.clear();
      metrics.snapshot_bytes += impl_->lease.Commit(
          std::move(impl_->snapshot_tokens), std::move(impl_->prompt_snapshot),
          std::move(checkpoint));
    } else {
      metrics.snapshot_bytes = impl_->lease.Commit(std::move(checkpoint));
    }
    metrics.component_cache = component_cache_metrics();
    if (metrics.component_cache) {
      metrics.disk_queued_bytes = metrics.component_cache->disk_queued_bytes;
      metrics.disk_enqueue_ms = metrics.component_cache->disk_enqueue_ms;
    }
    impl_.reset();
    return metrics;
  } catch (...) {
    Invalidate();
    return {};
  }
}

void TextRunnerPool::Request::Invalidate() noexcept {
  if (impl_ != nullptr) {
    if (impl_->snapshot_future.valid())
      impl_->snapshot_future.wait();
    dynamic_cast<TextRunnerState&>(impl_->lease.state())
        .SetCancellationCheck({});
    impl_->lease.Invalidate();
    impl_.reset();
  }
}

TextRunnerPool::TextRunnerPool(
    std::shared_ptr<TextModelRunner> runner, std::size_t state_count,
    std::optional<TextRunnerDiskCacheOptions> disk_cache,
    TextRunnerRamCacheOptions ram_cache)
    : impl_(std::make_unique<Impl>(std::move(runner), state_count,
                                   std::move(disk_cache), ram_cache)) {}

TextRunnerPool::~TextRunnerPool() = default;

const TextModelRunner& TextRunnerPool::runner() const noexcept {
  return *impl_->validated.runner;
}

std::size_t TextRunnerPool::capacity() const noexcept {
  return impl_->component_cache ? impl_->component_cache->capacity()
                                : impl_->cache->capacity();
}

TextExecutionPlan TextRunnerPool::SelectDecodePlan(
    std::size_t ready_requests) const {
  if (ready_requests == 0) {
    throw std::invalid_argument(
        "decode plan requires at least one ready request");
  }

  const auto serial =
      std::find_if(impl_->validated.plans.begin(), impl_->validated.plans.end(),
                   [](const TextExecutionPlan& plan) {
                     return plan.kind == TextExecutionPlanKind::kSerial &&
                            plan.physical_width == 1;
                   });
  if (ready_requests == 1) {
    return *serial;
  }

  const TextExecutionPlan* smallest_covering = nullptr;
  const TextExecutionPlan* widest_available = nullptr;
  for (const auto& plan : impl_->validated.plans) {
    if (plan.kind != TextExecutionPlanKind::kBatched) {
      continue;
    }
    if (widest_available == nullptr ||
        plan.physical_width > widest_available->physical_width) {
      widest_available = &plan;
    }
    if (plan.physical_width >= ready_requests &&
        (smallest_covering == nullptr ||
         plan.physical_width < smallest_covering->physical_width)) {
      smallest_covering = &plan;
    }
  }
  if (smallest_covering != nullptr) {
    return *smallest_covering;
  }
  if (widest_available != nullptr) {
    return *widest_available;
  }
  return *serial;
}

bool TextRunnerPool::TryPrefillCold(std::span<Request*> requests) {
  const bool tri = requests.size() == 3;
  const auto* flag = ::superroc::core::GetEnv("SUPERROC_TRI129");
  if (requests.size() != 2 && !(tri && flag && std::string_view(flag) == "1"))
    return false;
  const auto& runner = *impl_->validated.runner;
  const auto caps = impl_->validated.descriptor.capabilities;
  std::size_t rows = 0;
  for (auto* request : requests) {
    if (!request || !*request ||
        request->impl_->runner != impl_->validated.runner)
      return false;
    auto& r = *request->impl_;
    // All rows must be plain chat, or all plain workers whose individual
    // budget hints were already installed by SetPromptContext on lease.
    if (bool(r.context) != bool(requests.front()->impl_->context) ||
        (r.context &&
         (!r.context->PlainWorker() || !r.context->cache_identity.empty() ||
          !r.context->cache_prefixes.empty())))
      return false;
    if (r.prefill_offset || r.decode_ready || !r.state_reusable || r.stopped ||
        r.pending_selection || r.disk_store || r.canonical_min_pass ||
        r.lease.cache_hit() || r.lease.cached_tokens() ||
        !r.boundaries.empty() || !r.checkpoints.empty() ||
        r.snapshot_future.valid() || r.prompt_snapshot ||
        r.snapshot_tokens.size() != r.prompt.size() ||
        r.stable_prefix_position ||
        (caps.snapshot && !r.prompt_snapshot_attempted) ||
        r.prompt.size() < 32 || r.prompt.size() >= 64 || (tri && r.context) ||
        (rows += r.prompt.size()) >= (tri ? 128U : 96U))
      return false;
  }
  auto input = [](Request* request) -> TextRunnerColdInput {
    auto& r = *request->impl_;
    return {dynamic_cast<TextRunnerState&>(r.lease.state()), r.prompt,
            r.prompt_logits_hook ? &r.prompt_logits_hook : nullptr};
  };
  const TextRunnerColdInput storage[]{input(requests[0]), input(requests[1]),
                                      input(requests.back())};
  const auto inputs = std::span(storage).first(requests.size());
  for (std::size_t i = 1; i < inputs.size(); ++i)
    for (std::size_t j = 0; j < i; ++j)
      if (&inputs[i].state.get() == &inputs[j].state.get())
        return false;

  // As in Request::Prefill, allow a bounded pass to finish even if a client
  // disconnects. The scheduler checks each client again before publication.
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& r = *requests[i]->impl_;
    auto& state = inputs[i].state.get();
    r.state_reusable = false;
    state.SetRequestPromptTokens(r.prompt.size());
    runner.SetPrefillSampling(state, r.sampler.config());
    if (caps.partial_prefill_retention && r.cancelled)
      state.SetCancellationCheck({});
    r.lease.PreparePrefill(r.prompt.size());
  }
  const bool consumed = runner.TryPrefillCold(inputs);
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& r = *requests[i]->impl_;
    if (caps.partial_prefill_retention && r.cancelled)
      inputs[i].state.get().SetCancellationCheck(r.cancelled);
    if (consumed) {
      r.prefill_offset = r.prompt.size();
      r.decode_ready = true;
    }
    r.state_reusable = true;
  }
  return consumed;
}

std::vector<std::exception_ptr> TextRunnerPool::AdvanceBatch(
    std::span<Request*> requests, const TextExecutionPlan& plan) {
  if (plan.kind != TextExecutionPlanKind::kBatched || requests.size() < 2 ||
      requests.size() > plan.physical_width) {
    throw std::invalid_argument("invalid batched text execution plan");
  }
  if (std::find(impl_->validated.plans.begin(), impl_->validated.plans.end(),
                plan) == impl_->validated.plans.end()) {
    throw std::invalid_argument(
        "text runner does not support the requested batched plan");
  }

  std::vector<std::exception_ptr> failures(requests.size());
  std::vector<TextRunnerAdvance> advances;
  advances.reserve(requests.size());
  for (std::size_t index = 0; index < requests.size(); ++index) {
    auto* request = requests[index];
    if (request == nullptr || !*request ||
        request->impl_->runner != impl_->validated.runner ||
        !request->impl_->pending_selection.has_value()) {
      throw std::logic_error("invalid request in batched text advance");
    }
    const auto previous_requests = requests.first(index);
    if (std::find(previous_requests.begin(), previous_requests.end(),
                  request) != previous_requests.end()) {
      throw std::invalid_argument(
          "batched text advance contains a duplicate request");
    }
    advances.push_back({
        .state = dynamic_cast<TextRunnerState&>(request->impl_->lease.state()),
        .token = request->impl_->pending_selection->token,
        .failure = &failures[index],
    });
  }

  for (auto* request : requests) {
    request->CapturePromptSnapshot();
    request->impl_->state_reusable = false;
  }
  impl_->validated.runner->AdvanceBatch(advances);
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (!failures[i]) {
      requests[i]->impl_->pending_selection.reset();
      requests[i]->impl_->state_reusable = true;
    }
  }
  return failures;
}

std::vector<TextDecodeStep> TextRunnerPool::DecodeBatch(
    std::span<Request*> requests, std::span<const std::size_t> max_tokens,
    const TextExecutionPlan& plan) {
  if (plan.kind != TextExecutionPlanKind::kBatched || requests.size() < 2 ||
      requests.size() > plan.physical_width ||
      max_tokens.size() != requests.size()) {
    throw std::invalid_argument("invalid batched text decode plan");
  }
  if (std::find(impl_->validated.plans.begin(), impl_->validated.plans.end(),
                plan) == impl_->validated.plans.end()) {
    throw std::invalid_argument(
        "text runner does not support the requested batched plan");
  }

  std::vector<TextRunnerDecode> decodes;
  decodes.reserve(requests.size());
  for (std::size_t index = 0; index < requests.size(); ++index) {
    auto* request = requests[index];
    if (request == nullptr || !*request ||
        request->impl_->runner != impl_->validated.runner ||
        !request->impl_->decode_ready || request->impl_->stopped ||
        request->impl_->pending_selection.has_value() ||
        max_tokens[index] == 0) {
      throw std::logic_error("invalid request in batched text decode");
    }
    const auto previous_requests = requests.first(index);
    if (std::find(previous_requests.begin(), previous_requests.end(),
                  request) != previous_requests.end()) {
      throw std::invalid_argument(
          "batched text decode contains a duplicate request");
    }
    decodes.push_back({
        .state = dynamic_cast<TextRunnerState&>(request->impl_->lease.state()),
        .max_tokens = max_tokens[index],
        .sampler = request->impl_->sampler,
    });
  }

  for (auto* request : requests) {
    request->CapturePromptSnapshot();
    request->impl_->state_reusable = false;
  }
  auto steps = impl_->validated.runner->DecodeBatch(decodes);
  if (steps.size() != requests.size()) {
    throw std::runtime_error(
        "text runner returned an invalid decode batch size");
  }
  for (std::size_t index = 0; index < requests.size(); ++index) {
    auto& step = steps[index];
    if (step.failure)
      continue;
    auto& request = *requests[index]->impl_;
    if (step.execution_plan.physical_width == 0 ||
        step.execution_plan.physical_width > requests.size() ||
        (step.execution_plan.kind == TextExecutionPlanKind::kSerial &&
         step.execution_plan.physical_width != 1)) {
      throw std::runtime_error(
          "text runner returned an invalid execution width");
    }
    if (step.selections.size() > max_tokens[index] ||
        (step.selections.empty() && !step.stop)) {
      throw std::runtime_error(
          "text runner returned an invalid batched decode step");
    }
    for (const auto& selection : step.selections) {
      if (selection.stop) {
        throw std::runtime_error(
            "text runner batched decode contains an embedded stop selection");
      }
      request.sampler.Accept(selection.token);
      request.generated.push_back(selection.token);
    }
    request.stopped = step.stop;
    request.state_reusable = true;
  }
  return steps;
}

TextRunnerPool::Request TextRunnerPool::Acquire(
    std::vector<TextRunnerToken> prompt,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled,
    std::shared_ptr<const TextPromptContext> context, bool reuse_prompt,
    std::size_t cache_prefix_tokens, bool stop_at_eos) {
  sampling_config.Validate();
  if (prompt.empty()) {
    throw std::invalid_argument("text runner prompt must not be empty");
  }
  if (prompt.size() > impl_->validated.descriptor.max_context) {
    throw std::length_error("text runner prompt exceeds model context");
  }
  if (cache_prefix_tokens > prompt.size())
    throw std::invalid_argument("cache prefix exceeds prompt length");

  std::unique_lock admission(impl_->admission_mutex, std::defer_lock);
  while (!admission.try_lock_for(std::chrono::milliseconds(10))) {
    if (is_cancelled && is_cancelled())
      return {};
  }

  if (impl_->component_cache) {
    auto lease = impl_->component_cache->Acquire(
        prompt, is_cancelled, context, reuse_prompt, cache_prefix_tokens,
        stop_at_eos);
    if (!lease)
      return {};
    Request request(std::make_unique<Request::Impl>(
        impl_->validated.runner, nullptr, ServingCacheLease(std::move(lease)),
        std::move(prompt), std::vector<std::size_t>{}, sampling_config,
        std::move(context), cache_prefix_tokens, capacity() > 1,
        impl_->snapshot_floor_bytes));
    request.impl_->cancelled = is_cancelled;
    // For independent cold text requests, skip this request's planned
    // snapshots. A live frontier and scheduler-requested checkpoints may
    // still be published. This is a throughput option, not a privacy mode.
    // Different pass cuts can change rounding. Keep canonical and image
    // requests on their normal paths and never bypass a warm request.
    static const bool cold = [] {
      const char* e = ::superroc::core::GetEnv("SUPERROC_COLD_NO_SNAPSHOTS");
      return e && e[0] == '1' && e[1] == '\0';
    }();
    auto& state = *request.impl_;
    if (cold && !reuse_prompt && !SuperrocCanonicalCache() &&
        !state.lease.cache_hit() && state.prefill_offset == 0 &&
        (!state.context || (state.context->cache_identity.empty() &&
                            state.context->cache_prefixes.empty()))) {
      state.checkpoints.clear();
      state.stable_prefix_position = 0;
      state.snapshot_tokens = state.prompt;
      state.prompt_snapshot_attempted = true;
    }
    if (reuse_prompt) {
      const auto common = impl_->component_cache->CachedPrefixTokens(
          request.prompt(), request.impl_->context.get(), true);
      if (common >=
              request.prefill_position() + Request::kSharedPrefixMinTokens &&
          (common + Request::kSharedCheckpointSlack < request.prompt_tokens() ||
           (impl_->shared_prefix_max_boundaries &&
            common >= impl_->shared_prefix_min_tokens &&
            common < request.prompt_tokens()))) {
        static const bool grid = [] {
          const char* value =
              ::superroc::core::GetEnv("SUPERROC_FN_SHARED_GRID");
          return value && std::strcmp(value, "1") == 0;
        }();
        // Ordinary first branch, without a disk tier or a custom plan.
        // Leave warm continuations, images and canonical policy alone.
        if (grid && state.prefill_offset == 0 && capacity() == 1 &&
            !SuperrocCanonicalCache() && !impl_->disk_store &&
            impl_->validated.descriptor.state_abi ==
                "qwen38-flash-next-rocm-session-v1" &&
            state.checkpoints.empty() && !SuperrocTailCaptureTokens() &&
            (!state.context || (state.context->cache_identity.empty() &&
                                state.context->cache_prefixes.empty()))) {
          const auto target = FnSharedGridCut(common, request.prompt_tokens(),
                                              Request::kSharedPrefixMinTokens);
          if (target && request.ShareCheckpoint(target) == target) {
            state.fn_shared_grid_point = target;
            std::fprintf(stderr,
                         "FN_SHARED_GRID common=%zu target=%zu rows=%zu\n",
                         common, target, request.prompt_tokens());
          }
        } else {
          (void)request.ShareCheckpoint(common);
        }
      }
    }
    return request;
  }

  const std::span<const std::uint8_t> identity =
      context ? std::span<const std::uint8_t>(context->cache_identity)
              : std::span<const std::uint8_t>{};
  const std::span<const ContinuationInputPrefix> input_prefixes =
      context
          ? std::span<const ContinuationInputPrefix>(context->cache_prefixes)
          : std::span<const ContinuationInputPrefix>{};
  // Reuse full checkpoints as well as branching fallbacks. Both cache tiers
  // ensure unmarked legacy entries leave room for the stable boundary.
  static const bool admit_trace = [] {
    const char* e = std::getenv("SUPERROC_SERVE_ADMIT_TRACE");
    return e != nullptr && e[0] == '1';
  }();
  const auto lookup_start = admit_trace
                                ? std::chrono::steady_clock::now()
                                : std::chrono::steady_clock::time_point{};
  const auto timeline_acquire = std::chrono::steady_clock::now();
  ServingCacheLease lease = impl_->cache->Acquire(
      prompt, is_cancelled, identity,
      [&](ContinuationState& state) {
        auto& text_state = dynamic_cast<TextRunnerState&>(state);
        text_state.SetCancellationCheck(is_cancelled);
        text_state.SetStopAtEos(stop_at_eos);
        impl_->validated.runner->SetPromptContext(text_state, context);
      },
      reuse_prompt, cache_prefix_tokens, input_prefixes);
  const auto lookup_end = admit_trace ? std::chrono::steady_clock::now()
                                      : std::chrono::steady_clock::time_point{};
  if (!lease) {
    return {};
  }
  core::CacheTimeline(
      "event=acquire prompt=%zu hit=%d cached=%zu restore_bytes=%zu "
      "restore_ms=%.3f ms=%.3f",
      prompt.size(), lease.cache_hit() ? 1 : 0, lease.cached_tokens(),
      lease.restored_snapshot_bytes(), lease.restore_ms(),
      core::CacheTimelineSinceMs(timeline_acquire));
  // A live frontier can contain generated tokens beyond the prompt snapshot.
  // Freeze it before the first branch mutates it, so peers restore the same
  // decode history instead of feeding generated output through prefill.
  // Captures any required fallback immediately before prefill instead.
  if (impl_->cache->capacity() > 1 && lease.cache_hit() &&
      impl_->validated.descriptor.capabilities.snapshot &&
      impl_->validated.descriptor.capabilities.fork &&
      !(is_cancelled && is_cancelled())) {
    const auto prefix =
        std::span<const TextRunnerToken>(prompt).first(lease.cached_tokens());
    if (!lease.HasSnapshotFor(prefix)) {
      auto& runner = *impl_->validated.runner;
      auto& state = dynamic_cast<TextRunnerState&>(lease.state());
      std::size_t bytes = 0;
      std::shared_ptr<const TextRunnerSnapshot> snapshot;
      const auto started = std::chrono::steady_clock::now();
      try {
        if (runner.CheckpointPosition(state) != prefix.size())
          throw std::logic_error("live checkpoint position mismatch");
        bytes = runner.SnapshotPayloadBytes(state);
        if (lease.TryReserveSnapshot(bytes, prefix.size(), true)) {
          auto checked = TakeSnapshotChecked(
              runner, state, impl_->snapshot_floor_bytes, bytes, false);
          if (checked.floor_refused) {
            lease.SkipSnapshot(SnapshotEventReason::kHostFloor, bytes,
                               prefix.size());
          } else {
            snapshot = std::move(checked.snapshot);
            if (snapshot == nullptr)
              throw std::runtime_error("live checkpoint capture failed");
            if (lease.PublishSnapshot({prefix.begin(), prefix.end()},
                                      snapshot) == 0)
              snapshot.reset();
          }
        }
      } catch (...) {
        snapshot.reset();
        lease.SkipSnapshot(SnapshotEventReason::kCaptureFailure, bytes,
                           prefix.size());
      }
      if (snapshot) {
        if (impl_->disk_store) {
          try {
            const auto prefix_identity =
                PrefixInputIdentity(identity, input_prefixes, prefix.size());
            (void)impl_->disk_store->SaveAsync(
                impl_->validated.runner, {prefix.begin(), prefix.end()},
                snapshot, {prefix_identity.begin(), prefix_identity.end()});
          } catch (const std::exception& e) {
            // RAM branching does not depend on optional disk admission.
            if (Logger::Enabled(LogLevel::kDebug))
              Logger::Debug("cache", "event=disk_save_refused what=" +
                                         std::string(e.what()));
          } catch (...) {
            // RAM branching does not depend on optional disk admission.
            if (Logger::Enabled(LogLevel::kDebug))
              Logger::Debug("cache", "event=disk_save_refused what=unknown");
          }
        }
        std::ostringstream line;
        line << "event=live_checkpoint tokens=" << prefix.size()
             << " bytes=" << bytes << " capture_ms="
             << std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - started)
                    .count();
        Logger::Info("cache", line.str());
      }
    }
  }
  if (reuse_prompt && !lease.cache_hit() && impl_->disk_store != nullptr &&
      !(is_cancelled && is_cancelled())) {
    const auto restore_start = std::chrono::steady_clock::now();
    try {
      const auto restored = impl_->disk_store->RestoreLongestPrefix(
          *impl_->validated.runner,
          dynamic_cast<TextRunnerState&>(lease.state()), prompt, identity,
          cache_prefix_tokens, input_prefixes);
      if (restored.restored) {
        if (context)
          impl_->validated.runner->SetPromptContext(
              dynamic_cast<TextRunnerState&>(lease.state()), context);
        lease.AdoptRestoredPrefix(
            restored.token_count, restored.file_bytes,
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - restore_start)
                .count());
      } else {
        auto& state = dynamic_cast<TextRunnerState&>(lease.state());
        state.SetCancellationCheck(is_cancelled);
        impl_->validated.runner->SetPromptContext(state, context);
      }
    } catch (...) {
      lease.state().Invalidate();
      auto& state = dynamic_cast<TextRunnerState&>(lease.state());
      state.SetCancellationCheck(is_cancelled);
      impl_->validated.runner->SetPromptContext(state, context);
    }
  }
  std::vector<std::size_t> boundaries;
  // The disk tier's shared-prefix boundaries are a function of what the
  // store holds (and of the writer's timing), not of the prompt. A runner
  // whose prefill rounding depends on the pass shape is cut only on its own
  // plan, so it never takes one.
  const bool fixed_cuts =
      impl_->validated.descriptor.capabilities.deterministic_prefill_cuts;
  if (!fixed_cuts && reuse_prompt && impl_->disk_store != nullptr &&
      !(is_cancelled && is_cancelled())) {
    try {
      boundaries = impl_->disk_store->SharedPrefixBoundaries(
          *impl_->validated.runner, prompt, impl_->shared_prefix_min_tokens,
          impl_->shared_prefix_max_boundaries, identity, input_prefixes);
    } catch (...) {
      boundaries.clear();
    }
    std::erase_if(boundaries, [&lease](std::size_t boundary) {
      return boundary <= lease.cached_tokens();
    });
  }
  if (admit_trace) {
    const bool hit = lease.cache_hit();
    const double restore_ms = lease.restore_ms();
    const bool live = hit && restore_ms == 0.0 && !lease.restored_from_disk();
    const auto lookup = lease.lookup();
    const std::string miss(lookup.miss_reason.empty() ? "-"
                                                      : lookup.miss_reason);
    std::fprintf(
        stderr,
        "admit_trace lookup_ms=%.3f restore_ms=%.3f disk=%d hit=%d "
        "live=%d cached=%zu prompt=%zu restore_bytes=%zu miss=%s\n",
        std::chrono::duration<double, std::milli>(lookup_end - lookup_start)
            .count(),
        restore_ms, lease.restored_from_disk() ? 1 : 0, hit ? 1 : 0,
        live ? 1 : 0, lease.cached_tokens(), prompt.size(),
        lease.restored_snapshot_bytes(), miss.c_str());
  }
  Request request(std::make_unique<Request::Impl>(
      impl_->validated.runner, impl_->disk_store, std::move(lease),
      std::move(prompt), std::move(boundaries), sampling_config,
      std::move(context), cache_prefix_tokens, impl_->cache->capacity() > 1,
      impl_->snapshot_floor_bytes));
  request.impl_->cancelled = is_cancelled;
  // Leave all pass boundaries intact. Flint's prefill rounding depends on
  // pass shape. A single cold caller can avoid private copies at those
  // boundaries, while advancing the snapshot target as usual. A later
  // warm request can still use the live frontier, but gets no new fallback.
  static const bool skip_cold_copies = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_COLD_SKIP_COPIES");
    return e && std::string_view(e) == "1";
  }();
  auto& cold_state = *request.impl_;
  if (skip_cold_copies && !reuse_prompt && capacity() == 1 &&
      !impl_->disk_store && !SuperrocCanonicalCache() &&
      !cold_state.lease.cache_hit() && cold_state.prefill_offset == 0 &&
      (!cold_state.context || (cold_state.context->cache_identity.empty() &&
                               cold_state.context->cache_prefixes.empty()))) {
    cold_state.skip_private_copies = true;
    static const bool logged = [] {
      std::fprintf(stderr, "SUPERROC_COLD_SKIP_COPIES 1 (preserve cuts)\n");
      return true;
    }();
    (void)logged;
  }
  // Prompts that diverge from a retained one after a long common prefix,
  // such as new conversations under one system prompt, publish a checkpoint
  // at the divergence point. Later prompts sharing it restore it exactly
  // instead of the nearest grid checkpoint. A divergence in the last few
  // tokens, such as an edited final message, is already covered by this
  // request's own stable checkpoint; another copy would only take its RAM.
  if (reuse_prompt) {
    const auto shared = impl_->cache->CommonPrefixTokens(
        request.prompt(), identity, input_prefixes);
    if (shared >=
            request.prefill_position() + Request::kSharedPrefixMinTokens &&
        shared + Request::kSharedCheckpointSlack < request.prompt_tokens()) {
      const auto position = request.ShareCheckpoint(shared);
      if (position != 0 && Logger::Enabled(LogLevel::kDebug)) {
        std::ostringstream line;
        line << "event=shared_prefix_learned tokens=" << position
             << " cached=" << request.prefill_position()
             << " prompt_tokens=" << request.prompt_tokens();
        Logger::Debug("cache", line.str());
      }
    }
  }
  return request;
}

TextRunnerPool::Request TextRunnerPool::Acquire(
    std::vector<TextRunnerToken> prompt,
    const CancellationCheck& is_cancelled) {
  return Acquire(std::move(prompt), sampling::SamplingConfig{}, is_cancelled);
}

std::optional<TextPendingPublication> TextRunnerPool::PendingPublication(
    std::span<const TextRunnerToken> prompt, const TextPromptContext* context,
    std::uint64_t checkpoint_id) const {
  return impl_->component_cache ? impl_->component_cache->PendingPublication(
                                      prompt, context, checkpoint_id)
                                : std::nullopt;
}

std::size_t TextRunnerPool::CachedPrefixTokens(
    std::span<const TextRunnerToken> prompt,
    const TextPromptContext* context) const {
  if (impl_->component_cache)
    return impl_->component_cache->CachedPrefixTokens(prompt, context);
  if (context == nullptr)
    return impl_->cache->CachedPrefixTokens(prompt);
  return impl_->cache->CachedPrefixTokens(prompt, context->cache_identity,
                                          context->cache_prefixes);
}

}  // namespace superroc::server
