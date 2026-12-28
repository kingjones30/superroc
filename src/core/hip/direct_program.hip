#include "src/core/hip/direct_program.hpp"

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <cstring>
#include <cstdio>
#include <deque>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>

#include "src/core/env.hpp"
#include "src/core/hip/detail/direct_queue.hpp"
#include "src/core/hip/launch_schedule.hpp"

namespace superroc::hip {
namespace {

thread_local DirectNotes* current_notes = nullptr;

using detail::Command;
using detail::Kernel;
using detail::ListWriter;
constexpr std::uint32_t kQueuePackets = 8192;

std::uintptr_t AllocationOf(std::uintptr_t address) {
  hipDeviceptr_t base = nullptr;
  std::size_t size = 0;
  if (hipMemGetAddressRange(&base, &size,
                            reinterpret_cast<hipDeviceptr_t>(address)) !=
          hipSuccess ||
      base == nullptr)
    return 0;
  return reinterpret_cast<std::uintptr_t>(base);
}

/// Lists the allocations a launch reads and writes. Every pointer argument
/// counts for its whole allocation, and as a write unless the compiler proved
/// that the kernel only reads through it. A structure passed by value may hold
/// pointers: each of its words that names an allocation counts as a write.
void FindAccesses(Command* command,
                  std::unordered_map<std::uintptr_t, std::uintptr_t>* known) {
  const auto allocation = [&](std::uintptr_t address) {
    const auto [it, added] = known->try_emplace(address, 0);
    if (added)
      it->second = AllocationOf(address);
    return it->second;
  };
  for (const auto& argument : command->kernel->arguments) {
    if (argument.kind.starts_with("hidden_"))
      continue;
    const bool pointer = argument.kind == "global_buffer";
    for (std::uint32_t at = 0; at + sizeof(std::uintptr_t) <= argument.size;
         at += sizeof(std::uintptr_t)) {
      std::uintptr_t address = 0;
      std::memcpy(&address, command->arguments.data() + argument.offset + at,
                  sizeof(address));
      // Neither a null nor a small number is an address.
      constexpr std::uintptr_t kFirstPage = 1U << 16;
      if (address < kFirstPage)
        continue;
      const auto base = allocation(address);
      if (base != 0)
        command->needs.accesses.push_back({base, !pointer || argument.writes});
      else if (pointer)
        command->needs.unknown = true;
    }
  }
}

/// Lets launches that share no memory any of them writes run side by side,
/// group by group. Returns the number of groups.
std::size_t Schedule(std::vector<Command>* commands) {
  std::unordered_map<std::uintptr_t, std::uintptr_t> known;
  std::vector<LaunchNeeds> needs;
  needs.reserve(commands->size());
  for (auto& command : *commands) {
    FindAccesses(&command, &known);
    needs.push_back(command.needs);
  }
  const auto group = ScheduleLaunches(needs);
  std::vector<std::size_t> order(commands->size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::ranges::stable_sort(
      order, [&](std::size_t a, std::size_t b) { return group[a] < group[b]; });
  std::vector<Command> sorted;
  sorted.reserve(order.size());
  std::size_t groups = 0;
  for (std::size_t i = 0; i < order.size(); ++i) {
    sorted.push_back(std::move((*commands)[order[i]]));
    sorted.back().overlap = i != 0 && group[order[i]] == group[order[i - 1]];
    groups += sorted.back().overlap ? 0 : 1;
  }
  *commands = std::move(sorted);
  if (core::GetEnv("SUPERROC_DIRECT_QUEUE_TRACE") != nullptr) {
    std::size_t at = 0;
    for (const auto& command : *commands) {
      at += command.overlap ? 0 : 1;
      std::string text = command.needs.unknown ? " unknown" : "";
      for (const auto& access : command.needs.accesses) {
        char word[32];
        std::snprintf(word, sizeof(word), " %c%llx", access.writes ? 'w' : 'r',
                      static_cast<unsigned long long>(access.region));
        text += word;
      }
      std::fprintf(stderr, "DIRECT_TRACE %zu %s%s\n", at,
                   command.kernel->symbol.c_str(), text.c_str());
    }
  }
  return groups;
}

// The list is on where its register layout was proven on the chip; there
// SUPERROC_DIRECT_PM4=0 keeps the packets, byte for byte as before. Other
// chips take the packets unless the variable says 1.
bool Pm4Asked() {
  const char* text = core::GetEnv("SUPERROC_DIRECT_PM4");
  return text != nullptr && text[0] == '1' && text[1] == '\0';
}

bool Pm4Enabled() {
  const char* text = core::GetEnv("SUPERROC_DIRECT_PM4");
  if (text != nullptr && *text != '\0') return Pm4Asked();
  return detail::ListProven();
}

}  // namespace

DirectNotes::DirectNotes(hipStream_t stream)
    : stream_(stream), previous_(std::exchange(current_notes, this)) {}

DirectNotes::~DirectNotes() {
  current_notes = previous_;
}

std::size_t DirectNotes::NextNode() const {
  hipStreamCaptureStatus status{};
  unsigned long long id = 0;
  hipGraph_t graph = nullptr;
  std::size_t nodes = 0;
  if (hipStreamGetCaptureInfo_v2(stream_, &status, &id, &graph) != hipSuccess ||
      status != hipStreamCaptureStatusActive || graph == nullptr ||
      hipGraphGetNodes(graph, nullptr, &nodes) != hipSuccess)
    return SIZE_MAX;
  return nodes;
}

hipError_t DirectMemcpyAsync(void* dst, const void* src, std::size_t bytes,
                             hipMemcpyKind kind, hipStream_t stream) {
  auto* notes = current_notes;
  if (notes != nullptr && notes->stream_ == stream)
    notes->copies_.push_back({notes->NextNode(), dst, src, bytes});
  return hipMemcpyAsync(dst, src, bytes, kind, stream);
}

void DirectOverlap() {
  detail::NoteStepOverlap();
  if (current_notes != nullptr)
    current_notes->overlaps_.push_back(current_notes->NextNode());
}

struct DirectProgram::Impl {
  std::vector<hsa_kernel_dispatch_packet_t> packets;
  std::uint8_t* arguments{nullptr};
  detail::Signal done{};
  std::size_t groups{0};
  bool running{false};
  // Retained list form; unused unless the switch was on at build.
  std::uint32_t* list{nullptr};
  std::uint8_t vendor[64]{};
  std::uint32_t vendor_header{0};
  bool use_list{false};

  ~Impl() {
    detail::PoolFree(list);
    detail::PoolFree(arguments);
    detail::DestroySignal(done);
  }
};

DirectProgram::DirectProgram(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

DirectProgram::~DirectProgram() {
  std::string ignored;
  (void)Wait(&ignored);
}

std::size_t DirectProgram::size() const {
  return impl_->packets.size();
}

std::size_t DirectProgram::groups() const {
  return impl_->groups;
}

unsigned DirectProgram::Mode() {
  static const unsigned mode = [] {
    const char* text = core::GetEnv("SUPERROC_DIRECT_QUEUE");
    // Set to 0 the pass stays a HIP graph; set to 1 it keeps the graph's order.
    const bool set = text != nullptr && (text[0] == '0' || text[0] == '1') &&
                     text[1] == '\0';
    return set ? static_cast<unsigned>(text[0] - '0') : 2U;
  }();
  return mode;
}

std::unique_ptr<DirectProgram> DirectProgram::Build(hipGraph_t graph,
                                                    const DirectNotes& notes,
                                                    hipStream_t stream,
                                                    std::string* why) {
  if (!detail::QueueAvailable(why)) return nullptr;
  std::deque<Kernel> owned_kernels;
  std::size_t count = 0;
  if (hipGraphGetNodes(graph, nullptr, &count) != hipSuccess || count == 0) {
    *why = "the graph has no readable nodes";
    return nullptr;
  }
  if (count > kQueuePackets) {
    *why = "the pass is longer than the queue";
    return nullptr;
  }
  std::vector<hipGraphNode_t> nodes(count);
  if (hipGraphGetNodes(graph, nodes.data(), &count) != hipSuccess ||
      count != nodes.size()) {
    *why = "the graph's nodes cannot be read";
    return nullptr;
  }
  std::vector<Command> commands(count);
  auto copy = notes.copies().begin();
  for (std::size_t i = 0; i < count; ++i) {
    // One stream captures one chain. Anything else has an order this list
    // would not keep.
    hipGraphNode_t before[2]{};
    std::size_t depends = 2;
    if (hipGraphNodeGetDependencies(nodes[i], before, &depends) != hipSuccess ||
        depends != (i == 0 ? 0U : 1U) || (i != 0 && before[0] != nodes[i - 1])) {
      *why = "the graph is not one chain at node " + std::to_string(i);
      return nullptr;
    }
    hipGraphNodeType type{};
    if (hipGraphNodeGetType(nodes[i], &type) != hipSuccess) {
      *why = "a node has no type";
      return nullptr;
    }
    auto& command = commands[i];
    if (type == hipGraphNodeTypeKernel) {
      hipKernelNodeParams params{};
      if (hipGraphKernelNodeGetParams(nodes[i], &params) != hipSuccess ||
          params.func == nullptr) {
        *why = "a kernel node cannot be read";
        return nullptr;
      }
      const auto symbol = detail::KernelSymbol(params.func, stream);
      Kernel owned;
      if (symbol.empty() || !detail::CopyKernel(symbol, &owned, why)) {
        if (symbol.empty())
          *why = "a kernel has no name";
        return nullptr;
      }
      owned_kernels.push_back(std::move(owned));
      command.kernel = &owned_kernels.back();
      command.blocks = params.gridDim;
      command.block = params.blockDim;
      command.shared = params.sharedMemBytes;
      if (!detail::FillArguments(&command, params.kernelParams, why)) {
        *why += " (" + symbol + ")";
        return nullptr;
      }
    } else if (copy != notes.copies().end() && copy->node == i &&
               copy->bytes % sizeof(std::uint32_t) == 0 && copy->bytes != 0 &&
               reinterpret_cast<std::uintptr_t>(copy->dst) % 4 == 0 &&
               reinterpret_cast<std::uintptr_t>(copy->src) % 4 == 0) {
      Kernel owned;
      if (!detail::FindCopyKernel(&owned, stream, why)) return nullptr;
      owned_kernels.push_back(std::move(owned));
      command.kernel = &owned_kernels.back();
      std::uint64_t words = copy->bytes / sizeof(std::uint32_t);
      command.blocks = dim3(static_cast<unsigned>(std::clamp<std::uint64_t>(
          (words + 255) / 256, 1, 512)));
      command.block = dim3(256);
      void* dst = copy->dst;
      const void* src = copy->src;
      void* parameters[] = {static_cast<void*>(&dst), static_cast<void*>(&src),
                            static_cast<void*>(&words)};
      if (!detail::FillArguments(&command, parameters, why))
        return nullptr;
      ++copy;
    } else {
      *why = "node " + std::to_string(i) + " of type " +
             std::to_string(static_cast<int>(type)) + " is not a noted copy";
      return nullptr;
    }
  }
  if (copy != notes.copies().end()) {
    *why = "a noted copy is not in the graph";
    return nullptr;
  }
  std::size_t groups = count;
  if (Mode() == 2) {
    for (const auto node : notes.overlaps()) {
      if (node == 0 || node >= count) {
        *why = "an overlap note is outside the graph";
        return nullptr;
      }
      commands[node].needs.beside_previous = true;
    }
    const bool clean = hipPeekAtLastError() == hipSuccess;
    groups = Schedule(&commands);
    // Asking about an address HIP does not know leaves an error behind that
    // the next checked launch would take for its own.
    if (clean)
      (void)hipGetLastError();
  }

  auto impl = std::make_unique<Impl>();
  impl->groups = groups;
  constexpr std::size_t kAlign = 64;
  std::size_t bytes = 0;
  for (const auto& command : commands)
    bytes += (command.arguments.size() + kAlign - 1) / kAlign * kAlign;
  void* memory = detail::PoolAlloc(std::max(bytes, kAlign), 0);
  if (memory == nullptr) {
    *why = "no memory for kernel arguments";
    return nullptr;
  }
  impl->arguments = static_cast<std::uint8_t*>(memory);
  impl->done = detail::CreateSignal();
  if (impl->done.handle == 0) {
    *why = "the GPU cannot use the argument memory";
    return nullptr;
  }
  auto* at = impl->arguments;
  impl->packets.resize(count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto& command = commands[i];
    auto& packet = impl->packets[i];
    std::memset(&packet, 0, sizeof(packet));
    packet.workgroup_size_x = static_cast<std::uint16_t>(command.block.x);
    packet.workgroup_size_y = static_cast<std::uint16_t>(command.block.y);
    packet.workgroup_size_z = static_cast<std::uint16_t>(command.block.z);
    packet.grid_size_x = command.blocks.x * command.block.x;
    packet.grid_size_y = command.blocks.y * command.block.y;
    packet.grid_size_z = command.blocks.z * command.block.z;
    packet.private_segment_size = command.kernel->scratch;
    packet.group_segment_size = command.kernel->group + command.shared;
    packet.kernel_object = command.kernel->object;
    packet.kernarg_address = at;
    if (!command.arguments.empty())
      std::memcpy(at, command.arguments.data(), command.arguments.size());
    at += (command.arguments.size() + kAlign - 1) / kAlign * kAlign;
    const bool last = i + 1 == count;
    if (last)
      packet.completion_signal.handle = impl->done.handle;
    // An overlapping launch keeps the caches its group already refreshed. The
    // first launch sees what the host wrote, the last one shows it the result.
    const auto header =
        detail::DispatchHeader(!command.overlap || last,
               i == 0             ? HSA_FENCE_SCOPE_SYSTEM
               : command.overlap ? HSA_FENCE_SCOPE_NONE
                                 : HSA_FENCE_SCOPE_AGENT,
               last ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT);
    std::memcpy(&packet, &header, sizeof(header));
  }
  if (Pm4Enabled()) {
    // One list for the whole step; any launch it cannot express keeps
    // the packets above for the whole program.
    ListWriter writer;
    writer.AcquireSystem();
    bool listed = true;
    for (std::size_t i = 0; listed && i < count; ++i) {
      const bool last = i + 1 == count;
      if (i != 0 && (!commands[i].overlap || last)) writer.WaitCache();
      const auto kernarg = static_cast<std::uint64_t>(
          reinterpret_cast<std::uintptr_t>(
              impl->packets[i].kernarg_address));
      listed = detail::Listable(commands[i], kernarg, &writer);
      if (!listed && Pm4Asked())
        std::fprintf(stderr, "direct queue: launch %zu of %zu keeps the "
                     "packets (properties 0x%x, scratch %u)\n",
                     i, count, commands[i].kernel->props,
                     static_cast<unsigned>(commands[i].kernel->scratch));
    }
    if (listed) {
      writer.WaitFlush();
      writer.AcquireSystem();
      listed = writer.words.size() <= detail::kMaxListDwords;
    }
    if (listed) {
      const std::size_t bytes = std::max<std::size_t>(
          writer.words.size() * sizeof(std::uint32_t), kAlign);
      void* memory = detail::PoolAlloc(
          bytes, HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG);
      if (memory != nullptr) {
        impl->list = static_cast<std::uint32_t*>(memory);
        std::memcpy(impl->list, writer.words.data(),
                    writer.words.size() * sizeof(std::uint32_t));
        detail::BuildVendorPacket(impl->list, writer.words.size(),
                                  impl->done.handle, impl->vendor,
                                  &impl->vendor_header);
        impl->use_list = true;
      }
    }
  }
  return std::unique_ptr<DirectProgram>(new DirectProgram(std::move(impl)));
}

bool DirectProgram::Launch(std::string* error) {
  if (impl_->running && !Wait(error))
    return false;
  detail::ResetSignal(impl_->done);
  if (impl_->use_list) {
    if (!detail::SubmitVendor(impl_->vendor, impl_->vendor_header, error))
      return false;
  } else if (!detail::SubmitPackets(impl_->packets.data(),
                                    impl_->packets.size(), error)) {
    return false;
  }
  impl_->running = true;
  return true;
}

bool DirectProgram::Wait(std::string* error) {
  if (!impl_->running)
    return true;
  if (!detail::WaitSignal(impl_->done, error)) {
    impl_->running = false;
    return false;
  }
  impl_->running = false;
  return true;
}

}  // namespace superroc::hip
