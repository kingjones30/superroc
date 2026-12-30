#include "src/core/hip/detail/direct_queue.hpp"

#include <dlfcn.h>
#include <elf.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_ven_amd_loader.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <mutex>
#include <span>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "src/core/env.hpp"
#include "src/core/hip/detail/fat_binary.hpp"

namespace superroc::hip::detail {
namespace {

thread_local bool step_overlap = false;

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

/// The kernels of every code object HIP has loaded, by device symbol.
class Kernels {
public:
  const Kernel* Find(const std::string& symbol, std::string* why) {
    if (const auto it = kernels_.find(symbol); it != kernels_.end())
      return &it->second;
    if (OnHrx())
      ScanOwn();
    else
      Scan();
    const auto it = kernels_.find(symbol);
    if (it == kernels_.end()) {
      *why = "kernel " + symbol + " is not in a readable code object";
      return nullptr;
    }
    return &it->second;
  }

private:
  /// The code objects linked into this program, read where no HSA loader
  /// lists them. Their kernels have no address here.
  void ScanOwn() {
    if (std::exchange(own_read_, true)) return;
    hipDevice_t device = 0;
    hipDeviceProp_t props{};
    if (hipGetDevice(&device) != hipSuccess ||
        hipGetDeviceProperties(&props, device) != hipSuccess)
      return;
    const std::string_view name = props.gcnArchName;
    (void)ForEachCodeObject(
        OwnFatBinary(), name.substr(0, name.find(':')),
        [this](std::span<const std::uint8_t> file) { ReadFile(file, nullptr); });
  }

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
    ReadFile({reinterpret_cast<const std::uint8_t*>(base), size}, &executable);
  }

  /// `executable` is null for a file the HSA loader does not know.
  void ReadFile(std::span<const std::uint8_t> file,
                const hsa_executable_t* executable) {
    const std::uint64_t size = file.size();
    Elf64_Ehdr head;
    if (size < sizeof(head)) return;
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

  void ReadMetadata(const hsa_executable_t* executable,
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

  void ReadKernel(const hsa_executable_t* executable, Pack* pack) {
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
      } else if (executable == nullptr && key == ".kernarg_segment_size") {
        kernel.kernarg = static_cast<std::uint32_t>(pack->Number());
      } else {
        pack->Skip();
      }
    }
    if (executable == nullptr) {
      if (!pack->ok() || symbol.empty()) return;
      kernel.symbol = symbol;
      kernel.described = true;
      kernels_.emplace(std::move(symbol), std::move(kernel));
      return;
    }
    const auto& hsa = Runtime();
    hsa_executable_symbol_t found{};
    if (!pack->ok() || symbol.empty() ||
        hsa.hsa_executable_get_symbol_by_name(*executable, symbol.c_str(),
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
  bool own_read_{false};
};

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
  void Fail(const std::string& reason) {
    std::fprintf(stderr, "DIRECT_QUEUE failed: %s\n", reason.c_str());
    broken_.store(true, std::memory_order_release);
  }
  [[nodiscard]] std::uint64_t ReadIndex() const {
    if (queue_ == nullptr) return 0;
    return Runtime().hsa_queue_load_read_index_scacquire(queue_);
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

std::uint32_t HeaderRaw(bool barrier, hsa_fence_scope_t acquire,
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

}  // namespace

template <typename T>
void PutAt(std::uint8_t* segment, const Argument& at, T value) {
  std::memcpy(segment + at.offset, &value, sizeof(value));
}

bool WriteArguments(const Kernel& kernel, dim3 blocks, dim3 block,
                    std::uint32_t shared, void* const* parameters,
                    std::uint8_t* dst, std::string* why) {
  std::memset(dst, 0, kernel.kernarg);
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
      std::memcpy(dst + argument.offset, parameters[next++], argument.size);
      continue;
    }
    const auto axis = [&](const dim3& v) {
      return kind.back() == 'x' ? v.x : kind.back() == 'y' ? v.y : v.z;
    };
    if (kind.starts_with("hidden_block_count_")) {
      PutAt<std::uint32_t>(dst, argument, axis(blocks));
    } else if (kind.starts_with("hidden_group_size_")) {
      PutAt<std::uint16_t>(dst, argument,
                           static_cast<std::uint16_t>(axis(block)));
    } else if (kind == "hidden_grid_dims") {
      PutAt<std::uint16_t>(dst, argument, 3);
    } else if (kind == "hidden_dynamic_lds_size") {
      PutAt<std::uint32_t>(dst, argument, shared);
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

bool FillArguments(Command* command, void* const* parameters,
                   std::string* why) {
  command->arguments.assign(command->kernel->kernarg, 0);
  if (command->kernel->kernarg == 0) return true;
  return WriteArguments(*command->kernel, command->blocks, command->block,
                        command->shared, parameters,
                        command->arguments.data(), why);
}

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

bool OnHrx() {
  static const bool hrx = [] {
    const char* choice = core::GetEnv("SUPERROC_RUNTIME");
    if (choice != nullptr && std::string_view(choice) == "hrx") return true;
    Dl_info info{};
    void* const call = dlsym(RTLD_DEFAULT, "hipGetDeviceCount");
    return call != nullptr && dladdr(call, &info) != 0 &&
           info.dli_fname != nullptr &&
           std::string_view(info.dli_fname).find("hrx") !=
               std::string_view::npos;
  }();
  return hrx;
}

std::string KernelSymbol(const void* function, hipStream_t stream) {
  const char* name = hipKernelNameRefByPtr(function, stream);
  return name != nullptr && *name != '\0' ? std::string(name) + ".kd" : "";
}

bool QueueAvailable(std::string* why) {
  auto& queue = Queue::Instance();
  if (!queue.problem().empty()) {
    *why = queue.problem();
    return false;
  }
  if (queue.broken()) {
    *why = "the direct GPU queue failed";
    return false;
  }
  return true;
}

bool QueueBroken() { return Queue::Instance().broken(); }

void FailQueue(const std::string& reason) {
  Queue::Instance().Fail(reason);
}

std::uint64_t QueueReadIndex() { return Queue::Instance().ReadIndex(); }

bool CopyKernel(const std::string& symbol, Kernel* out, std::string* why) {
  auto& queue = Queue::Instance();
  const std::lock_guard<std::mutex> lock(queue.build_mutex);
  const Kernel* found = queue.kernels.Find(symbol, why);
  if (found == nullptr) return false;
  *out = *found;
  return true;
}

bool FindCopyKernel(Kernel* out, hipStream_t stream, std::string* why) {
  const auto symbol = KernelSymbol(
      reinterpret_cast<const void*>(DirectCopyKernel), stream);
  if (symbol.empty()) {
    *why = "a kernel has no name";
    return false;
  }
  if (CopyKernel(symbol, out, why)) return true;
  // Load the module this kernel lives in, then look again.
  DirectCopyKernel<<<1, 1, 0, nullptr>>>(nullptr, nullptr, 0);
  (void)hipStreamSynchronize(nullptr);
  return CopyKernel(symbol, out, why);
}

bool ListProven() {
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

void* PoolAlloc(std::size_t bytes, std::uint32_t flags) {
  const auto& hsa = Runtime();
  void* memory = nullptr;
  if (hsa.hsa_amd_memory_pool_allocate(hsa.kernarg, bytes, flags, &memory) !=
          HSA_STATUS_SUCCESS ||
      memory == nullptr)
    return nullptr;
  if (hsa.hsa_amd_agents_allow_access(1, &hsa.gpu, nullptr, memory) !=
      HSA_STATUS_SUCCESS) {
    (void)hsa.hsa_amd_memory_pool_free(memory);
    return nullptr;
  }
  return memory;
}

void PoolFree(void* memory) {
  if (memory != nullptr)
    (void)Runtime().hsa_amd_memory_pool_free(memory);
}

Signal CreateSignal() {
  hsa_signal_t signal{};
  if (Runtime().hsa_signal_create(0, 0, nullptr, &signal) !=
      HSA_STATUS_SUCCESS)
    return {};
  return {signal.handle};
}

void DestroySignal(Signal signal) {
  if (signal.handle != 0) {
    hsa_signal_t raw{};
    raw.handle = signal.handle;
    (void)Runtime().hsa_signal_destroy(raw);
  }
}

void ResetSignal(Signal signal) {
  hsa_signal_t raw{};
  raw.handle = signal.handle;
  Runtime().hsa_signal_store_relaxed(raw, 1);
}

bool WaitSignal(Signal signal, std::string* error) {
  const auto& hsa = Runtime();
  hsa_signal_t raw{};
  raw.handle = signal.handle;
  // Spins like the engine's HIP streams. A failed queue never signals, so the
  // wait looks at it every few milliseconds, and it counts the time without
  // any progress of the queue. Only time spent waiting here counts: a process
  // that was stopped for a while goes on.
  constexpr std::uint64_t kTicks = 400000;
  constexpr auto kLongest = std::chrono::milliseconds(50);
  auto last = QueueReadIndex();
  auto before = std::chrono::steady_clock::now();
  std::chrono::steady_clock::duration still{0};
  while (hsa.hsa_signal_wait_scacquire(raw, HSA_SIGNAL_CONDITION_LT, 1,
                                       kTicks, HSA_WAIT_STATE_ACTIVE) >= 1) {
    if (QueueBroken()) {
      *error = "the direct GPU queue failed";
      return false;
    }
    const auto now = std::chrono::steady_clock::now();
    still += std::min<std::chrono::steady_clock::duration>(now - before,
                                                           kLongest);
    before = now;
    if (const auto at = QueueReadIndex(); at != last) {
      last = at;
      still = {};
    } else if (still >= std::chrono::seconds(30)) {
      FailQueue("no progress for 30 seconds");
      *error = "the direct GPU queue failed";
      return false;
    }
  }
  return true;
}

void BuildVendorPacket(const void* list, std::size_t dwords,
                       std::uint64_t completion, std::uint8_t packet[64],
                       std::uint32_t* full_header) {
  std::memset(packet, 0, 64);
  const std::uint16_t header = static_cast<std::uint16_t>(
      (1u << HSA_PACKET_HEADER_BARRIER) |
      (static_cast<std::uint32_t>(HSA_FENCE_SCOPE_SYSTEM)
       << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
      (static_cast<std::uint32_t>(HSA_FENCE_SCOPE_SYSTEM)
       << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
  const std::uint16_t format = 1;
  std::memcpy(packet + 0, &header, sizeof(header));
  std::memcpy(packet + 2, &format, sizeof(format));
  const std::uint64_t address =
      reinterpret_cast<std::uintptr_t>(list);
  const std::uint32_t ib_header =
      (3u << 30) | (2u << 16) | (kOpIndirect << 8);
  const std::uint32_t lo = static_cast<std::uint32_t>(address) & ~3u;
  const std::uint32_t hi = static_cast<std::uint32_t>(address >> 32);
  const std::uint32_t size =
      static_cast<std::uint32_t>(dwords) | (1u << 23) | (3u << 28);
  const std::uint32_t remain = 10;
  std::memcpy(packet + 4, &ib_header, 4);
  std::memcpy(packet + 8, &lo, 4);
  std::memcpy(packet + 12, &hi, 4);
  std::memcpy(packet + 16, &size, 4);
  std::memcpy(packet + 20, &remain, 4);
  std::memcpy(packet + 56, &completion, sizeof(completion));
  *full_header = static_cast<std::uint32_t>(header) | (1u << 16);
}

bool SubmitVendor(const std::uint8_t packet[64], std::uint32_t full_header,
                  std::string* error) {
  return Queue::Instance().SubmitVendor(packet, full_header, error);
}

bool SubmitPackets(const hsa_kernel_dispatch_packet_t* packets,
                   std::size_t count, std::string* error) {
  return Queue::Instance().Submit(
      std::span<const hsa_kernel_dispatch_packet_t>(packets, count), error);
}

std::uint32_t DispatchHeader(bool barrier, int acquire, int release) {
  return HeaderRaw(barrier, static_cast<hsa_fence_scope_t>(acquire),
                   static_cast<hsa_fence_scope_t>(release));
}

void NoteStepOverlap() { step_overlap = true; }

bool TakeStepOverlap() { return std::exchange(step_overlap, false); }

}  // namespace superroc::hip::detail
