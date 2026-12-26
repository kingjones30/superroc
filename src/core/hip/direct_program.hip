#include "src/core/hip/direct_program.hpp"

#include <dlfcn.h>
#include <elf.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_ven_amd_loader.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <cstdio>
#include <map>
#include <mutex>
#include <numeric>
#include <span>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "src/core/env.hpp"
#include "src/core/hip/launch_schedule.hpp"

namespace superroc::hip {
namespace {

thread_local DirectNotes* current_notes = nullptr;

/// Stands in for the graph's copies: `words` 32-bit words, `stride` threads.
__global__ void DirectCopyKernel(uint32_t* __restrict__ dst,
                                 const uint32_t* __restrict__ src,
                                 uint64_t words) {
  const uint64_t stride = uint64_t{gridDim.x} * blockDim.x;
  for (uint64_t i = uint64_t{blockIdx.x} * blockDim.x + threadIdx.x; i < words;
       i += stride)
    dst[i] = src[i];
}

constexpr unsigned kCopyBlock = 256;
constexpr std::uint32_t kQueuePackets = 8192;
unsigned CopyBlocks(std::uint64_t words) {
  return static_cast<unsigned>(std::clamp<std::uint64_t>(
      (words + kCopyBlock - 1) / kCopyBlock, 1, 512));
}

/// The HSA calls used here, from the runtime HIP has already loaded.
struct Hsa {
#define SUPERROC_HSA_CALLS(X)                    \
  X(hsa_status_string)                           \
  X(hsa_iterate_agents)                          \
  X(hsa_agent_get_info)                          \
  X(hsa_system_get_major_extension_table)        \
  X(hsa_executable_get_symbol_by_name)           \
  X(hsa_executable_symbol_get_info)              \
  X(hsa_queue_create)                            \
  X(hsa_queue_add_write_index_relaxed)           \
  X(hsa_queue_load_read_index_scacquire)         \
  X(hsa_signal_create)                           \
  X(hsa_signal_destroy)                          \
  X(hsa_signal_store_relaxed)                    \
  X(hsa_signal_store_screlease)                  \
  X(hsa_signal_load_scacquire)                   \
  X(hsa_signal_wait_scacquire)                   \
  X(hsa_amd_agent_iterate_memory_pools)          \
  X(hsa_amd_memory_pool_get_info)                \
  X(hsa_amd_memory_pool_allocate)                \
  X(hsa_amd_memory_pool_free)                    \
  X(hsa_amd_agents_allow_access)
#define X(name) decltype(&::name) name{nullptr};
  SUPERROC_HSA_CALLS(X)
#undef X
  hsa_ven_amd_loader_1_03_pfn_t loader{};
  hsa_agent_t gpu{};
  hsa_agent_t cpu{};
  hsa_amd_memory_pool_t kernarg{};
  std::string problem;  ///< why the direct queue is not available

  Hsa() {
    void* lib = dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (lib == nullptr) {
      problem = "the HSA runtime is not loaded";
      return;
    }
#define X(call)                                                       \
  call = reinterpret_cast<decltype(call)>(dlsym(lib, #call));         \
  if (call == nullptr) {                                              \
    problem = "the HSA runtime has no " #call;                        \
    return;                                                           \
  }
    SUPERROC_HSA_CALLS(X)
#undef X
#undef SUPERROC_HSA_CALLS
    if (hsa_system_get_major_extension_table(HSA_EXTENSION_AMD_LOADER, 1,
                                             sizeof(loader), &loader) !=
            HSA_STATUS_SUCCESS ||
        loader.hsa_ven_amd_loader_iterate_executables == nullptr) {
      problem = "the HSA loader extension is too old";
      return;
    }
    FindAgents();
  }

  void FindAgents() {
    // The one GPU this process runs on. Several visible GPUs would need the
    // HIP device matched to its agent; those hosts keep the HIP graph.
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices != 1) {
      problem = "needs exactly one visible GPU";
      return;
    }
    std::pair<Hsa*, int> state{this, 0};
    (void)hsa_iterate_agents(
        [](hsa_agent_t agent, void* data) {
          auto& [self, gpus] = *static_cast<std::pair<Hsa*, int>*>(data);
          hsa_device_type_t type{};
          if (self->hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type) !=
              HSA_STATUS_SUCCESS)
            return HSA_STATUS_SUCCESS;
          if (type == HSA_DEVICE_TYPE_GPU) {
            self->gpu = agent;
            ++gpus;
          } else if (type == HSA_DEVICE_TYPE_CPU && self->cpu.handle == 0) {
            self->cpu = agent;
          }
          return HSA_STATUS_SUCCESS;
        },
        &state);
    if (state.second != 1 || cpu.handle == 0) {
      problem = "needs exactly one GPU agent";
      return;
    }
    (void)hsa_amd_agent_iterate_memory_pools(
        cpu,
        [](hsa_amd_memory_pool_t pool, void* data) {
          auto* self = static_cast<Hsa*>(data);
          hsa_amd_segment_t segment{};
          std::uint32_t flags = 0;
          (void)self->hsa_amd_memory_pool_get_info(
              pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment);
          (void)self->hsa_amd_memory_pool_get_info(
              pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
          if (segment == HSA_AMD_SEGMENT_GLOBAL &&
              (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) != 0)
            self->kernarg = pool;
          return HSA_STATUS_SUCCESS;
        },
        this);
    if (kernarg.handle == 0)
      problem = "no kernel argument memory";
  }

  [[nodiscard]] std::string Text(hsa_status_t status) const {
    const char* text = nullptr;
    (void)hsa_status_string(status, &text);
    return text != nullptr ? text : "unknown HSA error";
  }
};

const Hsa& Runtime() {
  static const Hsa hsa;
  return hsa;
}

/// Reads the MessagePack subset of a code object's kernel metadata.
class Pack {
public:
  explicit Pack(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}
  [[nodiscard]] bool ok() const { return ok_; }

  std::uint64_t Map() { return Count(0x80, 0xde, 0xdf); }
  std::uint64_t Array() { return Count(0x90, 0xdc, 0xdd); }
  std::string_view String() {
    const auto tag = Byte();
    std::uint64_t size = 0;
    if ((tag & 0xe0) == 0xa0)
      size = tag & 0x1f;
    else if (tag >= 0xd9 && tag <= 0xdb)
      size = Big(1U << (tag - 0xd9));
    else
      ok_ = false;
    if (!ok_ || size > bytes_.size() - at_) {
      ok_ = false;
      return {};
    }
    const auto* text = reinterpret_cast<const char*>(bytes_.data() + at_);
    at_ += size;
    return {text, static_cast<std::size_t>(size)};
  }
  std::uint64_t Number() {
    const auto tag = Byte();
    if (tag < 0x80)
      return tag;
    if (tag >= 0xcc && tag <= 0xcf)
      return Big(1U << (tag - 0xcc));
    if (tag >= 0xd0 && tag <= 0xd3)
      return Big(1U << (tag - 0xd0));
    ok_ = false;
    return 0;
  }
  void Skip(int depth = 0) {
    if (!ok_ || at_ >= bytes_.size() || depth > 32) {
      ok_ = false;
      return;
    }
    const auto tag = bytes_[at_];
    if ((tag & 0xf0) == 0x80 || tag == 0xde || tag == 0xdf) {
      for (auto n = 2 * Map(); ok_ && n != 0; --n)
        Skip(depth + 1);
    } else if ((tag & 0xf0) == 0x90 || tag == 0xdc || tag == 0xdd) {
      for (auto n = Array(); ok_ && n != 0; --n)
        Skip(depth + 1);
    } else if ((tag & 0xe0) == 0xa0 || (tag >= 0xd9 && tag <= 0xdb)) {
      (void)String();
    } else if (tag >= 0xe0 || tag == 0xc0 || tag == 0xc2 || tag == 0xc3) {
      ++at_;
    } else {
      (void)Number();
    }
  }

private:
  std::uint8_t Byte() {
    if (at_ >= bytes_.size()) {
      ok_ = false;
      return 0;
    }
    return bytes_[at_++];
  }
  std::uint64_t Big(unsigned size) {
    std::uint64_t value = 0;
    for (unsigned i = 0; i < size; ++i)
      value = value << 8 | Byte();
    return value;
  }
  std::uint64_t Count(std::uint8_t small, std::uint8_t mid, std::uint8_t wide) {
    const auto tag = Byte();
    if ((tag & 0xf0) == small)
      return tag & 0x0f;
    if (tag == mid)
      return Big(2);
    if (tag == wide)
      return Big(4);
    ok_ = false;
    return 0;
  }

  std::span<const std::uint8_t> bytes_;
  std::size_t at_{0};
  bool ok_{true};
};

struct Argument {
  std::uint32_t offset{0};
  std::uint32_t size{0};
  std::string kind;
  bool reads{true};   ///< false: the compiler proved it only writes
  bool writes{true};  ///< false: the compiler proved it only reads
};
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

/// The kernels of every code object HIP has loaded, by device symbol.
class Kernels {
public:
  const Kernel* Find(const std::string& symbol, std::string* why) {
    if (const auto it = kernels_.find(symbol); it != kernels_.end())
      return &it->second;
    Scan();
    const auto it = kernels_.find(symbol);
    if (it == kernels_.end()) {
      *why = "kernel " + symbol + " is not in a readable code object";
      return nullptr;
    }
    return &it->second;
  }

private:
  void Scan() {
    (void)Runtime().loader.hsa_ven_amd_loader_iterate_executables(
        [](hsa_executable_t executable, void* data) {
          auto* self = static_cast<Kernels*>(data);
          if (self->seen_.insert(executable.handle).second)
            (void)Runtime()
                .loader.hsa_ven_amd_loader_executable_iterate_loaded_code_objects(
                    executable,
                    [](hsa_executable_t exe, hsa_loaded_code_object_t object,
                       void* user) {
                      static_cast<Kernels*>(user)->Read(exe, object);
                      return HSA_STATUS_SUCCESS;
                    },
                    self);
          return HSA_STATUS_SUCCESS;
        },
        this);
    for (auto& [symbol, kernel] : kernels_) {
      if (!kernel.described)
        Describe(&kernel);
    }
  }

  // The descriptor behind a kernel's object carries its program state. The
  // loader holds its lock while it walks the executables, so this runs after
  // the walk.
  static void Describe(Kernel* described) {
    Kernel& kernel = *described;
    kernel.described = true;
  const void* host = nullptr;
  std::uint8_t kd[64]{};
  if (Runtime().loader.hsa_ven_amd_loader_query_host_address(
          reinterpret_cast<const void*>(kernel.object), &host) ==
              HSA_STATUS_SUCCESS &&
          host != nullptr) {
    std::memcpy(kd, host, sizeof(kd));
    const auto word = [&kd](std::size_t at) {
      std::uint32_t value = 0;
      std::memcpy(&value, kd + at, sizeof(value));
      return value;
    };
    const auto half = [&kd](std::size_t at) {
      std::uint16_t value = 0;
      std::memcpy(&value, kd + at, sizeof(value));
      return value;
    };
    std::int64_t offset = 0;
    std::memcpy(&offset, kd + 16, sizeof(offset));
    kernel.kd_private = word(4);
    kernel.entry =
        offset >= 0
            ? kernel.object + static_cast<std::uint64_t>(offset)
            : kernel.object - static_cast<std::uint64_t>(-offset);
    kernel.rsrc3 = word(44);
    kernel.rsrc1 = word(48);
    kernel.rsrc2 = word(52);
    kernel.props = half(56);
    kernel.preload = half(58);
    kernel.image_ok = kernel.entry != 0 && (kernel.entry & 0xff) == 0;
  }
  }

  void Read(hsa_executable_t executable, hsa_loaded_code_object_t object) {
    const auto& info =
        Runtime().loader.hsa_ven_amd_loader_loaded_code_object_get_info;
    std::uint32_t storage = 0;
    std::uint64_t base = 0;
    std::uint64_t size = 0;
    if (info(object,
             HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_CODE_OBJECT_STORAGE_TYPE,
             &storage) != HSA_STATUS_SUCCESS ||
        storage != HSA_VEN_AMD_LOADER_CODE_OBJECT_STORAGE_TYPE_MEMORY ||
        info(
            object,
            HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_CODE_OBJECT_STORAGE_MEMORY_BASE,
            &base) != HSA_STATUS_SUCCESS ||
        info(
            object,
            HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_CODE_OBJECT_STORAGE_MEMORY_SIZE,
            &size) != HSA_STATUS_SUCCESS ||
        base == 0 || size < sizeof(Elf64_Ehdr))
      return;
    const std::span<const std::uint8_t> file(
        reinterpret_cast<const std::uint8_t*>(base), size);
    Elf64_Ehdr head;
    std::memcpy(&head, file.data(), sizeof(head));
    if (std::memcmp(head.e_ident, ELFMAG, SELFMAG) != 0)
      return;
    for (unsigned i = 0; i < head.e_phnum; ++i) {
      const auto at = head.e_phoff + std::uint64_t{i} * head.e_phentsize;
      Elf64_Phdr segment;
      if (at > size || size - at < sizeof(segment))
        return;
      std::memcpy(&segment, file.data() + at, sizeof(segment));
      if (segment.p_type != PT_NOTE || segment.p_offset > size ||
          segment.p_filesz > size - segment.p_offset)
        continue;
      auto notes = file.subspan(segment.p_offset, segment.p_filesz);
      while (notes.size() >= sizeof(Elf64_Nhdr)) {
        Elf64_Nhdr note;
        std::memcpy(&note, notes.data(), sizeof(note));
        const std::uint64_t name = sizeof(note);
        const std::uint64_t body =
            name + ((std::uint64_t{note.n_namesz} + 3) & ~std::uint64_t{3});
        const std::uint64_t next =
            body + ((std::uint64_t{note.n_descsz} + 3) & ~std::uint64_t{3});
        if (body + note.n_descsz > notes.size())
          break;
        constexpr std::uint32_t kMetadata = 32;  // NT_AMDGPU_METADATA
        if (note.n_type == kMetadata)
          ReadMetadata(executable, notes.subspan(body, note.n_descsz));
        if (next >= notes.size())
          break;
        notes = notes.subspan(next);
      }
    }
  }

  void ReadMetadata(hsa_executable_t executable,
                    std::span<const std::uint8_t> bytes) {
    Pack pack(bytes);
    for (auto fields = pack.Map(); pack.ok() && fields != 0; --fields) {
      if (pack.String() != "amdhsa.kernels") {
        pack.Skip();
        continue;
      }
      for (auto count = pack.Array(); pack.ok() && count != 0; --count)
        ReadKernel(executable, &pack);
    }
  }

  void ReadKernel(hsa_executable_t executable, Pack* pack) {
    Kernel kernel;
    std::string symbol;
    for (auto fields = pack->Map(); pack->ok() && fields != 0; --fields) {
      const auto key = pack->String();
      if (key == ".symbol") {
        symbol = pack->String();
      } else if (key == ".args") {
        for (auto count = pack->Array(); pack->ok() && count != 0; --count) {
          Argument argument;
          for (auto parts = pack->Map(); pack->ok() && parts != 0; --parts) {
            const auto part = pack->String();
            if (part == ".offset")
              argument.offset = static_cast<std::uint32_t>(pack->Number());
            else if (part == ".size")
              argument.size = static_cast<std::uint32_t>(pack->Number());
            else if (part == ".value_kind")
              argument.kind = pack->String();
            else if (part == ".actual_access") {
              const auto access = pack->String();
              argument.reads = access != "write_only";
              argument.writes = access != "read_only";
            }
            else
              pack->Skip();
          }
          kernel.arguments.push_back(std::move(argument));
        }
      } else {
        pack->Skip();
      }
    }
    const auto& hsa = Runtime();
    hsa_executable_symbol_t found{};
    if (!pack->ok() || symbol.empty() ||
        hsa.hsa_executable_get_symbol_by_name(executable, symbol.c_str(),
                                              &hsa.gpu,
                                              &found) != HSA_STATUS_SUCCESS)
      return;
    const auto get = [&](hsa_executable_symbol_info_t what, void* out) {
      return hsa.hsa_executable_symbol_get_info(found, what, out) ==
             HSA_STATUS_SUCCESS;
    };
    if (get(HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kernel.object) &&
        get(HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE,
            &kernel.kernarg) &&
        get(HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE,
            &kernel.group) &&
        get(HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE,
            &kernel.scratch)) {
      kernel.symbol = symbol;
      kernels_.emplace(std::move(symbol), std::move(kernel));
    }
  }

  std::unordered_set<std::uint64_t> seen_;
  std::unordered_map<std::string, Kernel> kernels_;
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

template<typename T>
void Put(std::vector<std::uint8_t>* segment, const Argument& at, T value) {
  std::memcpy(segment->data() + at.offset, &value, sizeof(value));
}

/// Fills a command's argument segment from HIP's array of parameter pointers
/// and the values HIP adds itself.
bool FillArguments(Command* command, void* const* parameters,
                   std::string* why) {
  const auto& kernel = *command->kernel;
  command->arguments.assign(kernel.kernarg, 0);
  std::size_t next = 0;
  for (const auto& argument : kernel.arguments) {
    if (argument.offset > kernel.kernarg ||
        argument.size > kernel.kernarg - argument.offset) {
      *why = "a kernel argument lies outside its segment";
      return false;
    }
    const std::string_view kind = argument.kind;
    if (!kind.starts_with("hidden_")) {
      if (parameters == nullptr || parameters[next] == nullptr) {
        *why = "a kernel parameter is missing";
        return false;
      }
      std::memcpy(command->arguments.data() + argument.offset,
                  parameters[next++], argument.size);
      continue;
    }
    const auto axis = [&](const dim3& v) {
      return kind.back() == 'x' ? v.x : kind.back() == 'y' ? v.y : v.z;
    };
    if (kind.starts_with("hidden_block_count_")) {
      Put<std::uint32_t>(&command->arguments, argument, axis(command->blocks));
    } else if (kind.starts_with("hidden_group_size_")) {
      Put<std::uint16_t>(&command->arguments, argument,
                         static_cast<std::uint16_t>(axis(command->block)));
    } else if (kind == "hidden_grid_dims") {
      Put<std::uint16_t>(&command->arguments, argument, 3);
    } else if (kind == "hidden_dynamic_lds_size") {
      Put<std::uint32_t>(&command->arguments, argument, command->shared);
    } else if (!kind.starts_with("hidden_remainder_") &&
               !kind.starts_with("hidden_global_offset_") &&
               kind != "hidden_none") {
      // Host calls, heaps, printf: nothing in a generation pass needs them.
      *why = "a kernel uses " + argument.kind;
      return false;
    }
  }
  return true;
}

/// Runs each fork's side list beside its main list: the i-th launches of both
/// start together, and the next pair waits for them.
/// The allocation an address belongs to, 0 when HIP knows none.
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

/// The process's own GPU queue. Programs run on it one after another.
class Queue {
public:
  static Queue& Instance() {
    static Queue queue;
    return queue;
  }
  [[nodiscard]] const std::string& problem() const { return problem_; }
  [[nodiscard]] bool broken() const {
    return broken_.load(std::memory_order_acquire);
  }

  bool Submit(std::span<const hsa_kernel_dispatch_packet_t> packets,
              std::string* error) {
    const auto& hsa = Runtime();
    const std::lock_guard<std::mutex> lock(mutex_);
    if (broken()) {
      *error = "the direct GPU queue failed";
      return false;
    }
    const std::uint64_t first =
        hsa.hsa_queue_add_write_index_relaxed(queue_, packets.size());
    while (first + packets.size() -
               hsa.hsa_queue_load_read_index_scacquire(queue_) >
           queue_->size) {
      if (broken()) {
        *error = "the direct GPU queue failed";
        return false;
      }
    }
    auto* ring =
        static_cast<hsa_kernel_dispatch_packet_t*>(queue_->base_address);
    // The first packets ring the bell themselves, so the GPU is already busy
    // while the rest of the list is copied.
    constexpr std::size_t kHead = 24;
    for (std::size_t i = 0; i < packets.size(); ++i) {
      auto* slot = &ring[(first + i) & (queue_->size - 1)];
      constexpr std::size_t kHeader = sizeof(std::uint32_t);
      std::memcpy(reinterpret_cast<std::uint8_t*>(slot) + kHeader,
                  reinterpret_cast<const std::uint8_t*>(&packets[i]) + kHeader,
                  sizeof(*slot) - kHeader);
      std::uint32_t header = 0;
      std::memcpy(&header, &packets[i], sizeof(header));
      __atomic_store_n(reinterpret_cast<std::uint32_t*>(slot), header,
                       __ATOMIC_RELEASE);
      if (i + 1 == kHead || i + 1 == packets.size())
        hsa.hsa_signal_store_screlease(
            queue_->doorbell_signal,
            static_cast<hsa_signal_value_t>(first + i));
    }
    return true;
  }

  // Starts one retained list through a single vendor packet.
  bool SubmitVendor(const std::uint8_t packet[64],
                    std::uint32_t full_header, std::string* error) {
    const auto& hsa = Runtime();
    const std::lock_guard<std::mutex> lock(mutex_);
    if (broken()) {
      *error = "the direct GPU queue failed";
      return false;
    }
    const std::uint64_t first =
        hsa.hsa_queue_add_write_index_relaxed(queue_, 1);
    while (first + 1 - hsa.hsa_queue_load_read_index_scacquire(queue_) >
           queue_->size) {
      if (broken()) {
        *error = "the direct GPU queue failed";
        return false;
      }
    }
    auto* ring = static_cast<std::uint8_t*>(queue_->base_address);
    auto* slot = ring + ((first & (queue_->size - 1)) * 64);
    std::memcpy(slot + 4, packet + 4, 60);
    __atomic_store_n(reinterpret_cast<std::uint32_t*>(slot), full_header,
                     __ATOMIC_RELEASE);
    hsa.hsa_signal_store_screlease(
        queue_->doorbell_signal,
        static_cast<hsa_signal_value_t>(first));
    return true;
  }

  Kernels kernels;
  std::mutex build_mutex;

private:
  Queue() {
    const auto& hsa = Runtime();
    if (!hsa.problem.empty()) {
      problem_ = hsa.problem;
      return;
    }
    const auto status = hsa.hsa_queue_create(
        hsa.gpu, kQueuePackets, HSA_QUEUE_TYPE_MULTI,
        [](hsa_status_t code, hsa_queue_t*, void* data) {
          std::fprintf(stderr, "DIRECT_QUEUE failed: %s\n",
                       Runtime().Text(code).c_str());
          static_cast<Queue*>(data)->broken_.store(true,
                                                   std::memory_order_release);
        },
        this, UINT32_MAX, UINT32_MAX, &queue_);
    if (status != HSA_STATUS_SUCCESS)
      problem_ = "queue: " + hsa.Text(status);
  }

  hsa_queue_t* queue_{nullptr};
  std::string problem_;
  std::atomic<bool> broken_{false};
  std::mutex mutex_;
};

constexpr std::uint32_t Header(bool barrier, hsa_fence_scope_t acquire,
                               hsa_fence_scope_t release) {
  return static_cast<std::uint32_t>(HSA_PACKET_TYPE_KERNEL_DISPATCH)
             << HSA_PACKET_HEADER_TYPE |
         static_cast<std::uint32_t>(barrier) << HSA_PACKET_HEADER_BARRIER |
         static_cast<std::uint32_t>(acquire)
             << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE |
         static_cast<std::uint32_t>(release)
             << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE |
         std::uint32_t{3} << (16 + HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS);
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
  static const bool proven = [] {
    char name[64]{};
    const auto& hsa = Runtime();
    return hsa.gpu.handle != 0 &&
           hsa.hsa_agent_get_info(hsa.gpu, HSA_AGENT_INFO_NAME, name) ==
               HSA_STATUS_SUCCESS &&
           std::string_view(name) == "gfx1151";
  }();
  return proven;
}

// Command-list layout (legacy compute map; no other registers written).
constexpr std::uint32_t kOpSetShReg = 0x76;
constexpr std::uint32_t kOpDispatch = 0x15;
constexpr std::uint32_t kOpEventWrite = 0x46;
constexpr std::uint32_t kOpAcquireMem = 0x58;
constexpr std::uint32_t kOpIndirect = 0x3f;
constexpr std::uint32_t kRegNumThreadX = 0x207;
constexpr std::uint32_t kRegPgmLo = 0x20c;
constexpr std::uint32_t kRegPgmRsrc1 = 0x212;
constexpr std::uint32_t kRegLimits = 0x215;
constexpr std::uint32_t kRegPgmRsrc3 = 0x228;
constexpr std::uint32_t kRegUserData0 = 0x240;
constexpr std::uint32_t kMaxListDwords = 0x000fffff;

std::uint32_t ListPacket3(std::uint32_t op, std::uint32_t body,
                          bool compute) {
  return (3u << 30) | ((body - 1) << 16) | (op << 8) |
         (compute ? (1u << 1) : 0u);
}

// Writes register runs, skipping values this list already holds.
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
    const std::uint32_t body[7] = {0, 0xffffffffu, 0x00ffffffu,
                                   0, 0,          10u,
                                   0x00380u};
    words.push_back(ListPacket3(kOpAcquireMem, 7, false));
    words.insert(words.end(), body, body + 7);
  }
  void WaitFlush() {
    words.push_back(ListPacket3(kOpEventWrite, 1, false));
    words.push_back(0x407);
  }
  void AcquireSystem() {
    const std::uint32_t body[7] = {
        0, 0xffffffffu, 0xffu, 0, 0, 4u,
        (1u << 16) | (1u << 15) | (1u << 14) | (1u << 9) | (1u << 8) |
            (1u << 7) | (1u << 6) | (1u << 5) | (1u << 4) | 1u};
    words.push_back(ListPacket3(kOpAcquireMem, 7, false));
    words.insert(words.end(), body, body + 7);
  }
};

// True when one launch can be expressed as list commands.
bool Listable(const Command& command, std::uint64_t kernarg,
              ListWriter* writer) {
  const Kernel& kernel = *command.kernel;
  constexpr std::uint16_t kKnown = (1u << 0) | (1u << 3) | (1u << 10);
  const std::size_t prefix = (kernel.props & 1u) != 0 ? 4 : 0;
  const bool has_kernarg = (kernel.props & (1u << 3)) != 0;
  const std::size_t users = prefix + (has_kernarg ? 2 : 0);
  if (!kernel.image_ok || kernel.scratch != 0 || kernel.kd_private != 0 ||
      (kernel.rsrc2 & 1u) != 0 || (kernel.props & (1u << 11)) != 0 ||
      kernel.preload != 0 || (kernel.props & ~kKnown) != 0 ||
      ((kernel.rsrc2 >> 1) & 0x1fu) != users)
    return false;
  const std::uint64_t total = static_cast<std::uint64_t>(kernel.group) +
                              command.shared;
  const std::uint32_t blocks =
      static_cast<std::uint32_t>((total + 511) / 512);
  if (blocks > (0x00ff8000u >> 15)) return false;
  const std::uint32_t rsrc2 =
      (kernel.rsrc2 & ~0x00ff8000u) | (blocks << 15);
  const std::uint32_t pgm[2] = {
      static_cast<std::uint32_t>(kernel.entry >> 8),
      static_cast<std::uint32_t>(kernel.entry >> 40)};
  writer->Regs(kRegPgmLo, pgm, 2);
  const std::uint32_t rsrc[2] = {kernel.rsrc1, rsrc2};
  writer->Regs(kRegPgmRsrc1, rsrc, 2);
  writer->Regs(kRegPgmRsrc3, &kernel.rsrc3, 1);
  const std::uint32_t threads[3] = {command.block.x, command.block.y,
                                    command.block.z};
  writer->Regs(kRegNumThreadX, threads, 3);
  const std::uint32_t zero = 0;
  writer->Regs(kRegLimits, &zero, 1);
  std::uint32_t user[16]{};
  if (has_kernarg) {
    if (kernarg == 0) return false;
    user[prefix] = static_cast<std::uint32_t>(kernarg);
    user[prefix + 1] = static_cast<std::uint32_t>(kernarg >> 32);
  }
  if (users != 0) writer->Regs(kRegUserData0, user, users);
  writer->Dispatch(command, (kernel.props & (1u << 10)) != 0);
  return true;
}

std::string Symbol(const void* function, hipStream_t stream) {
  const char* name = hipKernelNameRefByPtr(function, stream);
  return name != nullptr && *name != '\0' ? std::string(name) + ".kd" : "";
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
  if (current_notes != nullptr)
    current_notes->overlaps_.push_back(current_notes->NextNode());
}

struct DirectProgram::Impl {
  std::vector<hsa_kernel_dispatch_packet_t> packets;
  std::uint8_t* arguments{nullptr};
  hsa_signal_t done{};
  std::size_t groups{0};
  bool running{false};
  // Retained list form; unused unless the switch was on at build.
  std::uint32_t* list{nullptr};
  std::uint8_t vendor[64]{};
  std::uint32_t vendor_header{0};
  bool use_list{false};

  ~Impl() {
    const auto& hsa = Runtime();
    if (list != nullptr)
      (void)hsa.hsa_amd_memory_pool_free(list);
    if (arguments != nullptr)
      (void)hsa.hsa_amd_memory_pool_free(arguments);
    if (done.handle != 0)
      (void)hsa.hsa_signal_destroy(done);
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
  auto& queue = Queue::Instance();
  if (!queue.problem().empty()) {
    *why = queue.problem();
    return nullptr;
  }
  const std::lock_guard<std::mutex> lock(queue.build_mutex);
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
  const auto copy_symbol =
      Symbol(reinterpret_cast<const void*>(DirectCopyKernel), stream);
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
      const auto symbol = Symbol(params.func, stream);
      command.kernel = symbol.empty() ? nullptr
                                      : queue.kernels.Find(symbol, why);
      if (command.kernel == nullptr) {
        if (symbol.empty())
          *why = "a kernel has no name";
        return nullptr;
      }
      command.blocks = params.gridDim;
      command.block = params.blockDim;
      command.shared = params.sharedMemBytes;
      if (!FillArguments(&command, params.kernelParams, why)) {
        *why += " (" + symbol + ")";
        return nullptr;
      }
    } else if (copy != notes.copies().end() && copy->node == i &&
               copy->bytes % sizeof(std::uint32_t) == 0 && copy->bytes != 0 &&
               reinterpret_cast<std::uintptr_t>(copy->dst) % 4 == 0 &&
               reinterpret_cast<std::uintptr_t>(copy->src) % 4 == 0) {
      command.kernel = queue.kernels.Find(copy_symbol, why);
      if (command.kernel == nullptr) {
        // Load the module this kernel lives in, then look again.
        DirectCopyKernel<<<1, 1, 0, nullptr>>>(nullptr, nullptr, 0);
        (void)hipStreamSynchronize(nullptr);
        command.kernel = queue.kernels.Find(copy_symbol, why);
      }
      if (command.kernel == nullptr)
        return nullptr;
      std::uint64_t words = copy->bytes / sizeof(std::uint32_t);
      command.blocks = dim3(CopyBlocks(words));
      command.block = dim3(kCopyBlock);
      void* dst = copy->dst;
      const void* src = copy->src;
      void* parameters[] = {static_cast<void*>(&dst), static_cast<void*>(&src),
                            static_cast<void*>(&words)};
      if (!FillArguments(&command, parameters, why))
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

  const auto& hsa = Runtime();
  auto impl = std::make_unique<Impl>();
  impl->groups = groups;
  constexpr std::size_t kAlign = 64;
  std::size_t bytes = 0;
  for (const auto& command : commands)
    bytes += (command.arguments.size() + kAlign - 1) / kAlign * kAlign;
  void* memory = nullptr;
  if (hsa.hsa_amd_memory_pool_allocate(hsa.kernarg, std::max(bytes, kAlign), 0,
                                       &memory) != HSA_STATUS_SUCCESS) {
    *why = "no memory for kernel arguments";
    return nullptr;
  }
  impl->arguments = static_cast<std::uint8_t*>(memory);
  if (hsa.hsa_amd_agents_allow_access(1, &hsa.gpu, nullptr, memory) !=
          HSA_STATUS_SUCCESS ||
      hsa.hsa_signal_create(0, 0, nullptr, &impl->done) != HSA_STATUS_SUCCESS) {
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
      packet.completion_signal = impl->done;
    // An overlapping launch keeps the caches its group already refreshed. The
    // first launch sees what the host wrote, the last one shows it the result.
    const auto header =
        Header(!command.overlap || last,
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
      listed = Listable(commands[i], kernarg, &writer);
      if (!listed && Pm4Asked())
        std::fprintf(stderr, "direct queue: launch %zu of %zu keeps the "
                     "packets (properties 0x%x, scratch %u)\n",
                     i, count, commands[i].kernel->props,
                     static_cast<unsigned>(commands[i].kernel->scratch));
    }
    if (listed) {
      writer.WaitFlush();
      writer.AcquireSystem();
      listed = writer.words.size() <= kMaxListDwords;
    }
    if (listed) {
      void* memory = nullptr;
      const std::size_t bytes = std::max<std::size_t>(
          writer.words.size() * sizeof(std::uint32_t), kAlign);
      if (hsa.hsa_amd_memory_pool_allocate(
              hsa.kernarg, bytes, HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG,
                                           &memory) ==
              HSA_STATUS_SUCCESS &&
          hsa.hsa_amd_agents_allow_access(1, &hsa.gpu, nullptr, memory) ==
              HSA_STATUS_SUCCESS) {
        impl->list = static_cast<std::uint32_t*>(memory);
        std::memcpy(impl->list, writer.words.data(),
                    writer.words.size() * sizeof(std::uint32_t));
        const std::uint64_t address = reinterpret_cast<std::uintptr_t>(
            impl->list);
        std::uint32_t first_header = 0;
        std::uint32_t last_header = 0;
        std::memcpy(&first_header, &impl->packets.front(),
                    sizeof(first_header));
        std::memcpy(&last_header, &impl->packets.back(),
                    sizeof(last_header));
        const std::uint16_t header = static_cast<std::uint16_t>(
            (1u << HSA_PACKET_HEADER_BARRIER) |
            (((first_header >> HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) &
              3u)
             << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
            (((last_header >> HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE) &
              3u)
             << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
        const std::uint16_t format = 1;
        std::memcpy(impl->vendor + 0, &header, sizeof(header));
        std::memcpy(impl->vendor + 2, &format, sizeof(format));
        const std::uint32_t ib_header =
            (3u << 30) | (2u << 16) | (kOpIndirect << 8);
        const std::uint32_t lo =
            static_cast<std::uint32_t>(address) & ~3u;
        const std::uint32_t hi =
            static_cast<std::uint32_t>(address >> 32);
        const std::uint32_t size =
            static_cast<std::uint32_t>(writer.words.size()) | (1u << 23) |
            (3u << 28);
        const std::uint32_t remain = 10;
        std::memcpy(impl->vendor + 4, &ib_header, 4);
        std::memcpy(impl->vendor + 8, &lo, 4);
        std::memcpy(impl->vendor + 12, &hi, 4);
        std::memcpy(impl->vendor + 16, &size, 4);
        std::memcpy(impl->vendor + 20, &remain, 4);
        std::memcpy(impl->vendor + 56, &impl->done, sizeof(impl->done));
        impl->vendor_header =
            static_cast<std::uint32_t>(header) | (1u << 16);
        impl->use_list = true;
      }
    }
  }
  return std::unique_ptr<DirectProgram>(new DirectProgram(std::move(impl)));
}

bool DirectProgram::Launch(std::string* error) {
  if (impl_->running && !Wait(error))
    return false;
  Runtime().hsa_signal_store_relaxed(impl_->done, 1);
  if (impl_->use_list) {
    if (!Queue::Instance().SubmitVendor(impl_->vendor,
                                        impl_->vendor_header, error))
      return false;
  } else if (!Queue::Instance().Submit(impl_->packets, error)) {
    return false;
  }
  impl_->running = true;
  return true;
}

bool DirectProgram::Wait(std::string* error) {
  if (!impl_->running)
    return true;
  const auto& hsa = Runtime();
  // Spins like the engine's HIP streams. A failed queue never signals, so the
  // wait looks at it every few milliseconds.
  constexpr std::uint64_t kTicks = 400000;
  while (hsa.hsa_signal_wait_scacquire(impl_->done, HSA_SIGNAL_CONDITION_LT, 1,
                                       kTicks, HSA_WAIT_STATE_ACTIVE) >= 1) {
    if (Queue::Instance().broken()) {
      impl_->running = false;
      *error = "the direct GPU queue failed";
      return false;
    }
  }
  impl_->running = false;
  return true;
}

}  // namespace superroc::hip
