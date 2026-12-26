// Chain bench: 1,000 dependent launches as barrier packets vs one list.
//
// Build the kernel object, then the bench (host side uses only the
// low-level runtime the direct queue already loads):
//   hipcc --offload-arch=gfx1151 --cuda-device-only \
//     --no-gpu-bundle-output -DPM4_CHAIN_KERNELS tools/prof/pm4_chain_bench.cpp \
//     -o pm4_kernels.hsaco
//   hipcc --offload-arch=gfx1151 tools/prof/pm4_chain_bench.cpp \
//     -o pm4_chain_bench -lhsa-runtime64
//   ./pm4_chain_bench pm4_kernels.hsaco
//
// Forms: a barrier packets; b list, full registers; c list, changed
// registers only; d as c without the cache action; e as c with four
// launches between waits. The work kernel runs in forms a and c.
// Each wait is capped at 2 s: on expiry this prints TIMEOUT and exits
// with code 3 without touching the queue again.

#ifdef PM4_CHAIN_KERNELS
#include <hip/hip_runtime.h>

// One thread adds 1; the next launch must see the new value.
extern "C" __global__ void k_add1(unsigned int* word) {
  if (threadIdx.x == 0 && blockIdx.x == 0) *word = *word + 1;
}
// Burns time on every thread, then chains on the same word.
extern "C" __global__ void k_work(unsigned int* word, unsigned int spin) {
  unsigned int sink = static_cast<unsigned int>(threadIdx.x + blockIdx.x);
  for (unsigned int i = 0; i < spin; ++i) sink = sink * 1664525u + i;
  if (threadIdx.x == 0 && blockIdx.x == 0) *word = *word + 1 + (sink & 0u);
}
#else

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_ven_amd_loader.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <vector>

namespace {

[[noreturn]] void Fail(const char* what, hsa_status_t status) {
  const char* text = nullptr;
  (void)hsa_status_string(status, &text);
  std::fprintf(stderr, "%s: %s\n", what, text ? text : "?");
  std::exit(2);
}
#define CHECK(x)                                  \
  do {                                            \
    const hsa_status_t s_ = (x);                  \
    if (s_ != HSA_STATUS_SUCCESS) Fail(#x, s_);   \
  } while (0)

// Low-level packet and register layout (legacy compute map).
constexpr std::uint32_t kType3 = 3u << 30;
std::uint32_t Packet3(std::uint32_t op, std::uint32_t body, bool comp) {
  return kType3 | ((body - 1) << 16) | (op << 8) | (comp ? 2u : 0u);
}
constexpr std::uint32_t kOpSetShReg = 0x76;
constexpr std::uint32_t kOpDispatch = 0x15;
constexpr std::uint32_t kOpEventWrite = 0x46;
constexpr std::uint32_t kOpAcquireMem = 0x58;
constexpr std::uint32_t kOpIndirectBuffer = 0x3f;
constexpr std::uint32_t kRegNumThreadX = 0x207;
constexpr std::uint32_t kRegPgmLo = 0x20c;
constexpr std::uint32_t kRegPgmRsrc1 = 0x212;
constexpr std::uint32_t kRegLimits = 0x215;
constexpr std::uint32_t kRegPgmRsrc3 = 0x228;
constexpr std::uint32_t kRegUserData0 = 0x240;
constexpr std::uint32_t kMaxListDwords = 0x000fffff;

struct Image {
  std::uint64_t object{0};
  std::uint32_t kernarg{0}, group{0}, priv{0};
  std::uint64_t entry{0};
  std::uint32_t rsrc1{0}, rsrc2{0}, rsrc3{0};
  bool wave32{false};
  std::size_t prefix_sgprs{0};  // zero words before the kernarg pointer
  bool has_kernarg{false};
};

hsa_agent_t g_gpu{};
hsa_ven_amd_loader_1_03_pfn_t g_loader{};

// Host copy of the 64-byte kernel descriptor behind an object handle.
bool ReadDescriptor(std::uint64_t object, std::uint8_t out[64]) {
  const void* host = nullptr;
  if (g_loader.hsa_ven_amd_loader_query_host_address(
          reinterpret_cast<const void*>(object), &host) !=
          HSA_STATUS_SUCCESS ||
      host == nullptr)
    return false;
  std::memcpy(out, host, 64);
  return true;
}

template <typename T>
T Load(const std::uint8_t* p, std::size_t at) {
  T value;
  std::memcpy(&value, p + at, sizeof(T));
  return value;
}

// Fills dispatch state; refuses what a list cannot run as-is.
bool FillImage(const char* name, hsa_executable_t exec, Image* image) {
  hsa_executable_symbol_t symbol{};
  if (hsa_executable_get_symbol_by_name(exec, name, &g_gpu, &symbol) !=
      HSA_STATUS_SUCCESS)
    return false;
  const auto get = [&](hsa_executable_symbol_info_t what, void* out) {
    return hsa_executable_symbol_get_info(symbol, what, out) ==
           HSA_STATUS_SUCCESS;
  };
  if (!get(HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &image->object) ||
      !get(HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE,
           &image->kernarg) ||
      !get(HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE,
           &image->group) ||
      !get(HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE,
           &image->priv))
    return false;
  std::uint8_t kd[64];
  if (!ReadDescriptor(image->object, kd)) return false;
  const std::uint32_t kd_private = Load<std::uint32_t>(kd, 4);
  const auto offset = Load<std::int64_t>(kd, 16);
  image->entry = offset >= 0
                     ? image->object + static_cast<std::uint64_t>(offset)
                     : image->object - static_cast<std::uint64_t>(-offset);
  image->rsrc3 = Load<std::uint32_t>(kd, 44);
  image->rsrc1 = Load<std::uint32_t>(kd, 48);
  image->rsrc2 = Load<std::uint32_t>(kd, 52);
  const std::uint16_t props = Load<std::uint16_t>(kd, 56);
  const std::uint16_t preload = Load<std::uint16_t>(kd, 58);
  image->wave32 = (props & (1u << 10)) != 0;
  // Scratch, a call stack, preload or extra user state: refuse.
  if (image->priv != 0 || kd_private != 0 || (image->rsrc2 & 1u) != 0 ||
      (props & (1u << 11)) != 0 || preload != 0)
    return false;
  constexpr std::uint16_t kKnown = (1u << 0) | (1u << 3) | (1u << 10);
  if ((props & ~kKnown) != 0) return false;
  image->prefix_sgprs = (props & 1u) != 0 ? 4 : 0;
  image->has_kernarg = (props & (1u << 3)) != 0;
  if (image->prefix_sgprs + (image->has_kernarg ? 2 : 0) >
      ((image->rsrc2 >> 1) & 0x1fu))
    return false;
  if (((image->rsrc2 >> 1) & 0x1fu) !=
      image->prefix_sgprs + (image->has_kernarg ? 2 : 0))
    return false;
  return (image->entry & 0xff) == 0;
}

// Register writer; in eliding mode repeats inside the list are skipped.
struct Writer {
  bool elide{false};
  std::map<std::uint32_t, std::uint32_t> seen;
  std::vector<std::uint32_t> words;
  void Regs(std::uint32_t first, const std::uint32_t* values,
            std::size_t count) {
    std::size_t i = 0;
    while (i < count) {
      if (elide) {
        const auto it = seen.find(first + static_cast<std::uint32_t>(i));
        if (it != seen.end() && it->second == values[i]) {
          ++i;
          continue;
        }
      }
      const std::size_t run = i;
      while (i < count) {
        if (elide) {
          const auto it = seen.find(first + static_cast<std::uint32_t>(i));
          if (it != seen.end() && it->second == values[i]) break;
          seen[first + static_cast<std::uint32_t>(i)] = values[i];
        }
        ++i;
      }
      words.push_back(Packet3(kOpSetShReg,
                              1 + static_cast<std::uint32_t>(i - run),
                              true));
      words.push_back(first + static_cast<std::uint32_t>(run));
      words.insert(words.end(), values + run, values + i);
    }
  }
  void Dispatch(std::uint32_t gx, std::uint32_t gy, std::uint32_t gz,
                bool wave32) {
    words.push_back(Packet3(kOpDispatch, 4, true));
    words.push_back(gx);
    words.push_back(gy);
    words.push_back(gz);
    words.push_back(0x0du | (wave32 ? (1u << 15) : 0u));
  }
  // Wait for earlier waves, then drop shader L0/L1; L2 is kept.
  void WaitCache(bool cache) {
    words.push_back(Packet3(kOpEventWrite, 1, false));
    words.push_back(0x407);  // partial flush, event 4
    if (!cache) return;
    const std::uint32_t body[7] = {0, 0xffffffffu, 0x00ffffffu,
                                   0, 0,          10u,
                                   0x00380u};
    words.push_back(Packet3(kOpAcquireMem, 7, false));
    words.insert(words.end(), body, body + 7);
  }
  void AcquireSystem() {
    const std::uint32_t body[7] = {
        0, 0xffffffffu, 0xffu, 0, 0, 4u,
        (1u << 16) | (1u << 15) | (1u << 14) | (1u << 9) | (1u << 8) |
            (1u << 7) | (1u << 6) | (1u << 5) | (1u << 4) | 1u};
    words.push_back(Packet3(kOpAcquireMem, 7, false));
    words.insert(words.end(), body, body + 7);
  }
};

// Appends one launch; false when the shape cannot be listed.
bool AppendLaunch(Writer* w, const Image& image, const std::uint32_t grid[3],
                  const std::uint16_t group[3], std::uint64_t kernarg) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(image.group);
  const std::uint32_t blocks =
      static_cast<std::uint32_t>((total + 511) / 512);
  if (blocks > (0x00ff8000u >> 15)) return false;
  const std::uint32_t rsrc2 =
      (image.rsrc2 & ~0x00ff8000u) | (blocks << 15);
  std::uint32_t groups[3];
  for (int axis = 0; axis < 3; ++axis) {
    if (group[axis] == 0 || grid[axis] % group[axis] != 0) return false;
    groups[axis] = grid[axis] / group[axis];
  }
  const std::uint32_t pgm[2] = {static_cast<std::uint32_t>(image.entry >> 8),
                                static_cast<std::uint32_t>(image.entry >> 40)};
  w->Regs(kRegPgmLo, pgm, 2);
  const std::uint32_t rsrc[2] = {image.rsrc1, rsrc2};
  w->Regs(kRegPgmRsrc1, rsrc, 2);
  w->Regs(kRegPgmRsrc3, &image.rsrc3, 1);
  const std::uint32_t threads[3] = {group[0], group[1], group[2]};
  w->Regs(kRegNumThreadX, threads, 3);
  const std::uint32_t zero = 0;
  w->Regs(kRegLimits, &zero, 1);
  std::uint32_t user[16]{};
  std::size_t n_user = image.prefix_sgprs;
  if (image.has_kernarg) {
    if (kernarg == 0) return false;
    user[n_user++] = static_cast<std::uint32_t>(kernarg);
    user[n_user++] = static_cast<std::uint32_t>(kernarg >> 32);
  }
  if (n_user != 0) w->Regs(kRegUserData0, user, n_user);
  w->Dispatch(groups[0], groups[1], groups[2], image.wave32);
  return true;
}

// wait_span 1: wait before every launch; 4: four run between waits.
std::vector<std::uint32_t> BuildList(const Image& image,
                                     const std::uint32_t grid[3],
                                     const std::uint16_t group[3],
                                     std::uint64_t kernarg, int launches,
                                     bool elide, bool cache, int wait_span) {
  Writer w;
  w.elide = elide;
  w.AcquireSystem();
  for (int i = 0; i < launches; ++i) {
    if (i != 0 && i % wait_span == 0) w.WaitCache(cache);
    if (!AppendLaunch(&w, image, grid, group, kernarg)) return {};
  }
  w.WaitCache(false);
  w.AcquireSystem();
  if (w.words.size() > kMaxListDwords) return {};
  return w.words;
}

hsa_queue_t* g_queue{nullptr};
hsa_signal_t g_done{};

// Waits at most 2 s; false means the caller must stop for good.
bool WaitDone() {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (hsa_signal_wait_scacquire(g_done, HSA_SIGNAL_CONDITION_LT, 1,
                                   100000, HSA_WAIT_STATE_ACTIVE) >= 1) {
    if (std::chrono::steady_clock::now() > deadline) return false;
  }
  return true;
}

void RingDoorbell(std::uint64_t first, std::size_t count) {
  hsa_signal_store_screlease(
      g_queue->doorbell_signal,
      static_cast<hsa_signal_value_t>(first + count - 1));
}

// Submits prebuilt packets the way the direct queue does today.
double RunPackets(const std::vector<hsa_kernel_dispatch_packet_t>& packets,
                  volatile unsigned int* counter, int launches,
                  bool* correct) {
  *counter = 0;
  hsa_signal_store_relaxed(g_done, 1);
  const std::uint64_t first =
      hsa_queue_add_write_index_relaxed(g_queue, packets.size());
  while (first + packets.size() -
             hsa_queue_load_read_index_scacquire(g_queue) >
         g_queue->size) {
  }
  auto* ring =
      static_cast<hsa_kernel_dispatch_packet_t*>(g_queue->base_address);
  const auto start = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < packets.size(); ++i) {
    auto* slot = &ring[(first + i) & (g_queue->size - 1)];
    std::memcpy(reinterpret_cast<std::uint8_t*>(slot) + 4,
                reinterpret_cast<const std::uint8_t*>(&packets[i]) + 4,
                sizeof(*slot) - 4);
    std::uint32_t header = 0;
    std::memcpy(&header, &packets[i], sizeof(header));
    __atomic_store_n(reinterpret_cast<std::uint32_t*>(slot), header,
                     __ATOMIC_RELEASE);
    if (i + 1 == 24 || i + 1 == packets.size())
      RingDoorbell(first, i + 1);
  }
  if (!WaitDone()) {
    std::printf("TIMEOUT\n");
    std::exit(3);
  }
  const double us =
      std::chrono::duration<double, std::micro>(
          std::chrono::steady_clock::now() - start)
          .count();
  *correct = *counter == static_cast<unsigned int>(launches);
  return us / launches;
}

// Starts a retained list with one vendor packet on the same queue.
double RunList(const std::uint8_t packet[64], std::uint32_t full_header,
               volatile unsigned int* counter, int launches,
               bool* correct) {
  *counter = 0;
  hsa_signal_store_relaxed(g_done, 1);
  const std::uint64_t first = hsa_queue_add_write_index_relaxed(g_queue, 1);
  while (first + 1 - hsa_queue_load_read_index_scacquire(g_queue) >
         g_queue->size) {
  }
  auto* ring = static_cast<std::uint8_t*>(g_queue->base_address);
  auto* slot = ring + ((first & (g_queue->size - 1)) * 64);
  const auto start = std::chrono::steady_clock::now();
  std::memcpy(slot + 4, packet + 4, 60);
  __atomic_store_n(reinterpret_cast<std::uint32_t*>(slot), full_header,
                   __ATOMIC_RELEASE);
  RingDoorbell(first, 1);
  if (!WaitDone()) {
    std::printf("TIMEOUT\n");
    std::exit(3);
  }
  const double us =
      std::chrono::duration<double, std::micro>(
          std::chrono::steady_clock::now() - start)
          .count();
  *correct = *counter == static_cast<unsigned int>(launches);
  return us / launches;
}

void VendorPacket(std::uint64_t address, std::uint32_t dwords,
                  std::uint8_t out[64], std::uint32_t* full_header) {
  std::memset(out, 0, 64);
  const std::uint16_t header = static_cast<std::uint16_t>(
      (1u << 8) | (2u << 9) | (2u << 11));  // barrier, system fences
  const std::uint16_t format = 1;
  std::memcpy(out + 0, &header, 2);
  std::memcpy(out + 2, &format, 2);
  const std::uint32_t pm4 = kType3 | (2u << 16) | (kOpIndirectBuffer << 8);
  const std::uint32_t lo = static_cast<std::uint32_t>(address) & ~3u;
  const std::uint32_t hi = static_cast<std::uint32_t>(address >> 32);
  const std::uint32_t size = dwords | (1u << 23) | (3u << 28);
  const std::uint32_t remain = 10;
  std::memcpy(out + 4, &pm4, 4);
  std::memcpy(out + 8, &lo, 4);
  std::memcpy(out + 12, &hi, 4);
  std::memcpy(out + 16, &size, 4);
  std::memcpy(out + 20, &remain, 4);
  std::memcpy(out + 56, &g_done, sizeof(g_done));
  *full_header = static_cast<std::uint32_t>(header) | (1u << 16);
}

double Median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "use: %s pm4_kernels.hsaco\n", argv[0]);
    return 2;
  }
  CHECK(hsa_init());
  CHECK(hsa_system_get_major_extension_table(
      HSA_EXTENSION_AMD_LOADER, 1, sizeof(g_loader), &g_loader));
  hsa_agent_t cpu{};
  std::array<hsa_agent_t, 2> agents{};
  CHECK(hsa_iterate_agents(
      [](hsa_agent_t agent, void* data) {
        hsa_device_type_t type{};
        (void)hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
        auto* out = static_cast<std::array<hsa_agent_t, 2>*>(data);
        if (type == HSA_DEVICE_TYPE_GPU && (*out)[0].handle == 0)
          (*out)[0] = agent;
        if (type == HSA_DEVICE_TYPE_CPU && (*out)[1].handle == 0)
          (*out)[1] = agent;
        return HSA_STATUS_SUCCESS;
      },
      &agents));
  g_gpu = agents[0];
  cpu = agents[1];
  if (g_gpu.handle == 0 || cpu.handle == 0) {
    std::fprintf(stderr, "REFUSED no gpu or cpu agent\n");
    return 2;
  }
  std::ifstream file(argv[1], std::ios::binary);
  const std::vector<char> object((std::istreambuf_iterator<char>(file)),
                                 std::istreambuf_iterator<char>());
  if (object.empty()) {
    std::fprintf(stderr, "REFUSED empty kernel object\n");
    return 2;
  }
  hsa_code_object_reader_t reader{};
  CHECK(hsa_code_object_reader_create_from_memory(object.data(),
                                                  object.size(), &reader));
  hsa_executable_t exec{};
  CHECK(hsa_executable_create_alt(
      HSA_PROFILE_BASE, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr,
      &exec));
  CHECK(hsa_executable_load_agent_code_object(exec, g_gpu, reader, nullptr,
                                              nullptr));
  CHECK(hsa_executable_freeze(exec, nullptr));
  Image add1, work;
  if (!FillImage("k_add1.kd", exec, &add1) ||
      !FillImage("k_work.kd", exec, &work)) {
    std::fprintf(stderr,
                 "REFUSED kernel needs scratch, a call stack, preload, "
                 "extra user state or an unreadable descriptor\n");
    return 2;
  }
  hsa_amd_memory_pool_t arg_pool{}, data_pool{};
  const auto find_pools = [](hsa_agent_t agent, bool kernarg,
                             hsa_amd_memory_pool_t* out) {
    struct State {
      bool kernarg;
      hsa_amd_memory_pool_t* out;
    } state{kernarg, out};
    (void)hsa_amd_agent_iterate_memory_pools(
        agent,
        [](hsa_amd_memory_pool_t pool, void* data) {
          auto* self = static_cast<State*>(data);
          hsa_amd_segment_t segment{};
          std::uint32_t flags = 0;
          (void)hsa_amd_memory_pool_get_info(
              pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment);
          (void)hsa_amd_memory_pool_get_info(
              pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
          if (segment != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
          if (self->kernarg ==
              ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) != 0))
            *self->out = pool;
          return HSA_STATUS_SUCCESS;
        },
        &state);
  };
  find_pools(cpu, true, &arg_pool);
  find_pools(g_gpu, false, &data_pool);
  void* counter_mem = nullptr;
  void* kernarg_mem = nullptr;
  CHECK(hsa_amd_memory_pool_allocate(data_pool, 4096, 0, &counter_mem));
  CHECK(hsa_amd_memory_pool_allocate(arg_pool, 4096, 0, &kernarg_mem));
  CHECK(hsa_amd_agents_allow_access(1, &g_gpu, nullptr, counter_mem));
  CHECK(hsa_amd_agents_allow_access(1, &g_gpu, nullptr, kernarg_mem));
  auto* counter = static_cast<volatile unsigned int*>(counter_mem);
  CHECK(hsa_queue_create(g_gpu, 4096, HSA_QUEUE_TYPE_MULTI, nullptr,
                         nullptr, 0, 0, &g_queue));
  CHECK(hsa_signal_create(1, 0, nullptr, &g_done));
  constexpr int kLaunches = 1000;
  constexpr int kRuns = 20;
  const auto kernarg_of = [&](const Image& image, std::uint32_t spin) {
    auto* at = static_cast<std::uint8_t*>(kernarg_mem);
    std::memcpy(at, &counter_mem, 8);
    if (image.kernarg >= 16) std::memcpy(at + 8, &spin, 4);
    return static_cast<std::uint64_t>(
        reinterpret_cast<std::uintptr_t>(kernarg_mem));
  };
  struct Case {
    const char* name;
    const Image* image;
    std::uint32_t grid[3];
    std::uint16_t group[3];
    std::uint32_t spin;
    int form;  // 0 packets; 1 full; 2 elided; 3 no cache; 4 span four
  };
  const std::uint16_t kGroup[3] = {64, 1, 1};
  const Case cases[] = {
      {"a packets add1", &add1, {64, 1, 1}, {64, 1, 1}, 0, 0},
      {"b list-full add1", &add1, {64, 1, 1}, {64, 1, 1}, 0, 1},
      {"c list-elided add1", &add1, {64, 1, 1}, {64, 1, 1}, 0, 2},
      {"d list-nocache add1", &add1, {64, 1, 1}, {64, 1, 1}, 0, 3},
      {"e list-span4 add1", &add1, {64, 1, 1}, {64, 1, 1}, 0, 4},
      {"a packets work40", &work, {40 * 64, 1, 1}, {64, 1, 1}, 3000, 0},
      {"c list-elided work40", &work, {40 * 64, 1, 1}, {64, 1, 1},
       3000, 2},
  };
  (void)kGroup;
  for (const auto& test : cases) {
    const std::uint64_t kernarg = kernarg_of(*test.image, test.spin);
    std::vector<double> times;
    bool correct = true;
    if (test.form == 0) {
      std::vector<hsa_kernel_dispatch_packet_t> packets(kLaunches);
      for (int i = 0; i < kLaunches; ++i) {
        auto& packet = packets[i];
        std::memset(&packet, 0, sizeof(packet));
        packet.workgroup_size_x = test.group[0];
        packet.workgroup_size_y = test.group[1];
        packet.workgroup_size_z = test.group[2];
        packet.grid_size_x = test.grid[0];
        packet.grid_size_y = test.grid[1];
        packet.grid_size_z = test.grid[2];
        packet.private_segment_size = test.image->priv;
        packet.group_segment_size = test.image->group;
        packet.kernel_object = test.image->object;
        packet.kernarg_address =
            reinterpret_cast<void*>(static_cast<std::uintptr_t>(kernarg));
        const bool last = i + 1 == kLaunches;
        if (last) packet.completion_signal = g_done;
        const std::uint32_t header =
            (static_cast<std::uint32_t>(HSA_PACKET_TYPE_KERNEL_DISPATCH)
             << HSA_PACKET_HEADER_TYPE) |
            (1u << HSA_PACKET_HEADER_BARRIER) |
            (static_cast<std::uint32_t>(
                 i == 0 ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT)
             << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
            (static_cast<std::uint32_t>(
                 last ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT)
             << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE) |
            (3u << (16 + HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS));
        std::memcpy(&packet, &header, sizeof(header));
      }
      for (int run = 0; run < kRuns; ++run) {
        bool ok = false;
        times.push_back(RunPackets(packets, counter, kLaunches, &ok));
        correct = correct && ok;
      }
    } else {
      const bool elide = test.form != 1;
      const bool cache = test.form != 3;
      const int span = test.form == 4 ? 4 : 1;
      const auto words = BuildList(*test.image, test.grid, test.group,
                                   kernarg, kLaunches, elide, cache,
                                   span);
      if (words.empty()) {
        std::fprintf(stderr, "REFUSED %s cannot be listed\n", test.name);
        return 2;
      }
      void* list_mem = nullptr;
      CHECK(hsa_amd_memory_pool_allocate(
          arg_pool, words.size() * sizeof(std::uint32_t),
          HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG, &list_mem));
      CHECK(hsa_amd_agents_allow_access(1, &g_gpu, nullptr, list_mem));
      std::memcpy(list_mem, words.data(),
                  words.size() * sizeof(std::uint32_t));
      std::uint8_t packet[64];
      std::uint32_t full_header = 0;
      VendorPacket(
          static_cast<std::uint64_t>(
              reinterpret_cast<std::uintptr_t>(list_mem)),
          static_cast<std::uint32_t>(words.size()), packet, &full_header);
      for (int run = 0; run < kRuns; ++run) {
        bool ok = false;
        times.push_back(RunList(packet, full_header, counter, kLaunches,
                                &ok));
        correct = correct && ok;
      }
      (void)hsa_amd_memory_pool_free(list_mem);
    }
    std::printf("%-22s %8.3f us/launch count=%s\n", test.name,
                Median(times), correct ? "right" : "WRONG");
    std::fflush(stdout);
  }
  return 0;
}

#endif  // PM4_CHAIN_KERNELS

