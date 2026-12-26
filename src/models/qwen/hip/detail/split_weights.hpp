#pragma once
#include <sys/mman.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>

#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/layer_placement.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace superroc::hip {
// Gather the exact references used by the normal loader, then allocate
// two aligned arenas. Shard metadata and unused tensors consume no VRAM.
class SplitWeights {
  struct Record {
    std::size_t group, bytes, offset{};
    bool gpu{};
  };
  using Tensor = models::QwenTensorRef;
  std::map<const void*, Record> unique_;
  std::vector<Tensor*> refs_;
  std::vector<std::size_t> sizes_;
  unsigned cpu_;
  std::size_t cpu_bytes_{};
  const char* gpu_ = std::getenv("SUPERROC_GPU_LAYERS");
  const char* budget_ = std::getenv("SUPERROC_WEIGHT_MIB");

public:
  SplitWeights(std::size_t count, unsigned cpu)
      : sizes_(count + 1), cpu_(cpu) {}
  bool Active() const { return cpu_ || gpu_ || budget_; }
  bool Collect(Tensor& t, std::size_t group,
               std::span<const core::GgufMappedRegion> shards) {
    if (t.empty())
      return true;
    const auto ptr = reinterpret_cast<std::uintptr_t>(t.data);
    const auto bytes = t.EncodedSizeBytes();
    if (!bytes || bytes > t.available_bytes)
      return false;
    bool valid = false;
    for (auto& s : shards) {
      auto base = reinterpret_cast<std::uintptr_t>(s.data);
      if (ptr >= base && ptr - base < s.size &&
          bytes <= s.size - (ptr - base)) {
        valid = true;
        break;
      }
    }
    if (!valid || group >= sizes_.size())
      return false;
    // These tensors stay in the original reader mapping, for CPU use only.
    if (group < cpu_) {
      cpu_bytes_ = placement::Add(cpu_bytes_, bytes);
      return true;
    }
    auto [it, fresh] = unique_.emplace(t.data, Record{group, bytes});
    if (!fresh && it->second.bytes != bytes)
      return false;
    if (fresh)
      sizes_[group] = placement::Add(sizes_[group], placement::Align(bytes));
    refs_.push_back(&t);
    return true;
  }

  placement::Plan Calculate(bool preview = false) {
    using namespace placement;
    if (gpu_ && budget_)
      throw std::invalid_argument(
          "choose either GPU layers or a weight budget");
    std::size_t free = 0, total = 0;
    HIP_CHECK(hipMemGetInfo(&free, &total));
    const auto shared = sizes_.back();
    sizes_.pop_back();
    const auto cap =
        budget_ ? std::min(Budget(budget_, free), free)
                : (preview && !gpu_ && !cpu_ ? Budget("auto", free) : free);
    auto plan =
        Choose(sizes_, shared, cpu_, gpu_ ? Number(gpu_) : Unlimited, cap);
    if (cpu_ && !budget_ && !gpu_ && plan.mapped_bytes)
      throw std::runtime_error(
          "GPU suffix exceeds free VRAM. Increase --cpu-layers or add "
          "--weight-budget-mib auto");
    std::fprintf(preview ? stdout : stderr,
                 "[placement] cpu_layers=%u gpu_compute_layers=%zu "
                 "gpu_resident_layers=%zu mapped_layers=%zu shared=%s "
                 "gpu_weight_bytes=%zu mapped_weight_bytes=%zu "
                 "cpu_weight_bytes=%zu budget_bytes=%zu\n",
                 cpu_, sizes_.size() - cpu_, sizes_.size() - plan.first_gpu,
                 plan.first_gpu - cpu_, plan.shared_on_gpu ? "gpu" : "host",
                 plan.gpu_bytes, plan.mapped_bytes, cpu_bytes_, cap);
    return plan;
  }

  void Upload(std::vector<QwenGpuWeightRegion>& regions) {
    using namespace placement;
    const auto plan = Calculate();
    regions.resize(2);
    auto& local = regions[0];
    auto& mapped = regions[1];
    if (plan.gpu_bytes) {
      local.size = plan.gpu_bytes;
      HIP_CHECK(hipMalloc(&local.device_data, local.size));
      local.owns_device_copy = true;
    }
    if (plan.mapped_bytes) {
      // Avoid faulting in an impossible pinned allocation on a smaller host.
      std::ifstream info("/proc/meminfo");
      std::string key;
      std::size_t kib;
      while (info >> key >> kib) {
        if (key == "MemAvailable:") {
          if ((plan.mapped_bytes - 1) / 1024 >= kib)
            throw std::runtime_error("system RAM too small for mapped weights");
          break;
        }
        info.ignore(4096, '\n');
      }
      mapped.size = plan.mapped_bytes;
      auto* buf = mmap(nullptr, mapped.size, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (buf == MAP_FAILED)
        throw std::runtime_error("cannot allocate mapped weight RAM");
      mapped.host_copy = buf;
    }
    std::size_t used[2]{};
    for (auto& [src, r] : unique_) {
      r.gpu = r.group == sizes_.size() ? plan.shared_on_gpu
                                       : r.group >= plan.first_gpu;
      const auto idx = r.gpu ? 0 : 1;
      r.offset = used[idx];
      used[idx] = Add(used[idx], Align(r.bytes));
      if (used[idx] > regions[idx].size)
        throw std::logic_error("invalid weight offsets");
      if (r.gpu) {
        HIP_CHECK(hipMemcpy(static_cast<char*>(local.device_data) + r.offset,
                            src, r.bytes, hipMemcpyHostToDevice));
      } else {
        std::memcpy(static_cast<char*>(mapped.host_copy) + r.offset, src,
                    r.bytes);
      }
    }
    if (mapped.size) {
      auto status =
          hipHostRegister(mapped.host_copy, mapped.size,
                          hipHostRegisterMapped | hipHostRegisterReadOnly);
      if (status != hipSuccess) {
        (void)munmap(mapped.host_copy, mapped.size);
        mapped.host_copy = nullptr;
        HIP_CHECK(status);
      }
      HIP_CHECK(
          hipHostGetDevicePointer(&mapped.device_data, mapped.host_copy, 0));
    }
    for (auto* ref : refs_) {
      const auto& r = unique_.at(ref->data);
      ref->data = static_cast<const char*>(regions[r.gpu ? 0 : 1].device_data) +
                  r.offset;
      ref->available_bytes = r.bytes;
    }
  }
};
}  // namespace superroc::hip
