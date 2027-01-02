#include "src/core/gguf_reader.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <regex>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "src/core/env.hpp"
#include "src/core/host_memory.hpp"
#include "src/core/loom_gguf.hpp"
#include "src/core/model_family.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/packed16.hpp"
#include "src/core/rocm_fp4/fp4_steps.hpp"

namespace superroc::core {

namespace {

// Every part of a set stays open while the model is in use.
constexpr std::uint32_t kMaxSplitParts = 4096;
constexpr std::size_t kMaxOverlayFiles = 256;

constexpr std::array<char, 4> kGgufMagic = {'G', 'G', 'U', 'F'};

template<typename T>
bool ReadPod(const std::uint8_t* data, std::size_t size, std::size_t& offset,
             T& out) {
  if (offset > size || sizeof(T) > size - offset) {
    return false;
  }
  std::memcpy(&out, data + offset, sizeof(T));
  offset += sizeof(T);
  return true;
}

bool ReadString(const std::uint8_t* data, std::size_t size, std::size_t& offset,
                std::string_view& out) {
  std::uint64_t len = 0;
  if (!ReadPod(data, size, offset, len)) {
    return false;
  }
  if (offset > size || len > size - offset) {
    return false;
  }
  out = std::string_view(reinterpret_cast<const char*>(data + offset), len);
  offset += len;
  return true;
}

}  // namespace

GgufReader::~GgufReader() {
  if (owns_mmap_ && mmap_addr_ != nullptr && size_ > 0) {
    munmap(mmap_addr_, size_);
  }
  if (anon_addr_ != nullptr && anon_size_ > 0) {
    munmap(anon_addr_, anon_size_);
  }
  if (converted_fd_ >= 0) {
    close(converted_fd_);
  }
  if (fd_ >= 0) {
    close(fd_);
  }
}

GgufReader::GgufReader(GgufReader&& other) noexcept
    : data_(other.data_),
      mmap_addr_(other.mmap_addr_),
      size_(other.size_),
      fd_(other.fd_),
      owns_mmap_(other.owns_mmap_),
      anon_addr_(other.anon_addr_),
      anon_size_(other.anon_size_),
      converted_fd_(other.converted_fd_),
      converted_lines_(std::move(other.converted_lines_)),
      converted_bytes_(other.converted_bytes_),
      version_(other.version_),
      alignment_(other.alignment_),
      metadata_(std::move(other.metadata_)),
      tensors_(std::move(other.tensors_)),
      tensor_index_(std::move(other.tensor_index_)),
      mapped_regions_(std::move(other.mapped_regions_)),
      identity_regions_(std::move(other.identity_regions_)),
      rocmfpx_repacked_(other.rocmfpx_repacked_),
      shards_(std::move(other.shards_)) {
  other.data_ = nullptr;
  other.mmap_addr_ = nullptr;
  other.size_ = 0;
  other.fd_ = -1;
  other.owns_mmap_ = false;
  other.anon_addr_ = nullptr;
  other.anon_size_ = 0;
  other.converted_fd_ = -1;
  other.rocmfpx_repacked_ = false;
}

GgufReader& GgufReader::operator=(GgufReader&& other) noexcept {
  if (this != &other) {
    if (owns_mmap_ && mmap_addr_ != nullptr && size_ > 0) {
      munmap(mmap_addr_, size_);
    }
    if (anon_addr_ != nullptr && anon_size_ > 0) {
      munmap(anon_addr_, anon_size_);
    }
    if (converted_fd_ >= 0) {
      close(converted_fd_);
    }
    if (fd_ >= 0) {
      close(fd_);
    }

    data_ = other.data_;
    mmap_addr_ = other.mmap_addr_;
    size_ = other.size_;
    fd_ = other.fd_;
    owns_mmap_ = other.owns_mmap_;
    anon_addr_ = other.anon_addr_;
    anon_size_ = other.anon_size_;
    converted_fd_ = other.converted_fd_;
    converted_lines_ = std::move(other.converted_lines_);
    converted_bytes_ = other.converted_bytes_;
    version_ = other.version_;
    alignment_ = other.alignment_;
    metadata_ = std::move(other.metadata_);
    tensors_ = std::move(other.tensors_);
    tensor_index_ = std::move(other.tensor_index_);
    mapped_regions_ = std::move(other.mapped_regions_);
    identity_regions_ = std::move(other.identity_regions_);
    rocmfpx_repacked_ = other.rocmfpx_repacked_;
    shards_ = std::move(other.shards_);

    other.data_ = nullptr;
    other.mmap_addr_ = nullptr;
    other.size_ = 0;
    other.fd_ = -1;
    other.owns_mmap_ = false;
    other.anon_addr_ = nullptr;
    other.anon_size_ = 0;
    other.converted_fd_ = -1;
    other.converted_lines_.clear();
    other.converted_bytes_ = 0;
    other.rocmfpx_repacked_ = false;
  }
  return *this;
}

std::unique_ptr<GgufReader> GgufReader::OpenFile(
    const std::filesystem::path& path, std::string* error_msg, FileRole role) {
  std::vector<std::filesystem::path> declared;
  if (path.native().starts_with(loom_gguf::kPrefix)) {
    if (role == FileRole::kSidecar) {
      if (error_msg)
        *error_msg = "loom-gguf: use the sidecar's own GGUF path";
      return nullptr;
    }
    try {
      declared = loom_gguf::Resolve(path.native());
    } catch (const std::exception& e) {
      if (error_msg)
        *error_msg = std::string("loom-gguf: ") + e.what();
      return nullptr;
    }
  }
  const auto& source = declared.empty() ? path : declared.front();
  auto first = OpenSingleFile(source, error_msg);
  if (!first) {
    return nullptr;
  }

  const auto split_count = first->GetMetadataUint32("split.count").value_or(1U);
  if (first->FindMetadata("split.count") &&
      (!first->GetMetadataUint32("split.count") || split_count == 0 ||
       split_count > kMaxSplitParts)) {
    if (error_msg)
      *error_msg = "Invalid GGUF split count";
    return nullptr;
  }
  if (!declared.empty()) {
    const auto index = first->GetMetadataUint32("split.no");
    if (declared.size() != split_count ||
        (first->FindMetadata("split.no") && (!index || *index != 0))) {
      if (error_msg)
        *error_msg =
            "loom-gguf: file order or count disagrees with GGUF split metadata";
      return nullptr;
    }
    const auto arch =
        first->GetMetadataString("general.architecture").value_or("");
    if (!FindModelFamily(arch)) {
      if (error_msg)
        *error_msg = "loom-gguf: unsupported target architecture '" +
                     std::string(arch) + "'";
      return nullptr;
    }
  }
  if (split_count > 1) {
    first = OpenSplitFileSet(source, std::move(first), error_msg, declared);
    if (!first) {
      return nullptr;
    }
  }
  if (role == FileRole::kMetadata) {
    return first;
  }
  if (role == FileRole::kSidecar) {
    return RepackRocmFpx(ResolveFp4Steps(std::move(first), error_msg),
                         error_msg);
  }
  auto model = ResolveFp4Steps(ApplyTensorOverlay(std::move(first), error_msg),
                               error_msg);
  if (role == FileRole::kModelStored) {
    return model;
  }
  return RepackRocmFpx(
      WidenRouters(RepackQwenMoeExperts(std::move(model), error_msg),
                   error_msg),
      error_msg);
}

std::unique_ptr<GgufReader> GgufReader::ResolveFp4Steps(
    std::unique_ptr<GgufReader> base, std::string* error_msg) {
  if (base == nullptr) {
    return nullptr;
  }
  int set = 0;
  for (auto& tensor : base->tensors_) {
    int own = 1;
    switch (tensor.type) {
      case GgmlType::kQ4_0_ROCMFP4:
      case GgmlType::kQ4_0_ROCMFP4_FAST:
        break;
      case GgmlType::kQ4_0_ROCMFP4_STEPS2:
        tensor.type = GgmlType::kQ4_0_ROCMFP4;
        own = 2;
        break;
      case GgmlType::kQ4_0_ROCMFP4_FAST_STEPS2:
        tensor.type = GgmlType::kQ4_0_ROCMFP4_FAST;
        own = 2;
        break;
      case GgmlType::kQ4_0_ROCMFP4_STEPS3:
        tensor.type = GgmlType::kQ4_0_ROCMFP4;
        own = 3;
        break;
      case GgmlType::kQ4_0_ROCMFP4_FAST_STEPS3:
        tensor.type = GgmlType::kQ4_0_ROCMFP4_FAST;
        own = 3;
        break;
      case GgmlType::kQ4_0_ROCMFP4_STEPS4:
        tensor.type = GgmlType::kQ4_0_ROCMFP4;
        own = 4;
        break;
      case GgmlType::kQ4_0_ROCMFP4_FAST_STEPS4:
        tensor.type = GgmlType::kQ4_0_ROCMFP4_FAST;
        own = 4;
        break;
      case GgmlType::kQ4_0_ROCMFP4_FINE:
        own = 4;
        break;
      default:
        continue;
    }
    if (set != 0 && set != own) {
      if (error_msg != nullptr) {
        *error_msg = "The file mixes two sets of 4-bit steps: " +
                     std::string(tensor.name);
      }
      return nullptr;
    }
    set = own;
  }
  if (set != 0 && !ClaimFp4Steps(set, error_msg)) {
    return nullptr;
  }
  return base;
}

std::unique_ptr<GgufReader> GgufReader::RepackRocmFpx(
    std::unique_ptr<GgufReader> base, std::string* error_msg) {
  if (base == nullptr) {
    return nullptr;
  }
  std::size_t repack_count = 0;
  for (const auto& tensor : base->tensors_) {
    if (tensor.type == GgmlType::kQ8_0_ROCMFPX) {
      ++repack_count;
    }
  }
  if (repack_count == 0) {
    return base;
  }

  const std::size_t alignment =
      base->alignment_ != 0 ? static_cast<std::size_t>(base->alignment_) : 32;
  const std::size_t count = base->tensors_.size();
  std::vector<std::size_t> new_bytes(count, 0);
  std::vector<std::size_t> offsets(count, 0);
  std::vector<std::size_t> blocks(count, 0);
  std::size_t total = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const auto& tensor = base->tensors_[i];
    std::size_t bytes = tensor.size_bytes;
    if (tensor.type == GgmlType::kQ8_0_ROCMFPX) {
      const std::uint64_t elements = tensor.ElementCount();
      const std::size_t tensor_blocks = static_cast<std::size_t>(elements / 32);
      if (tensor_blocks == 0 ||
          tensor_blocks > std::numeric_limits<std::size_t>::max() /
                              sizeof(quant::block_q8_0)) {
        if (error_msg != nullptr) {
          *error_msg = "Q8_0_ROCMFPX tensor has no repackable blocks: " +
                       std::string(tensor.name);
        }
        return nullptr;
      }
      blocks[i] = tensor_blocks;
      bytes = tensor_blocks * sizeof(quant::block_q8_0);
    }
    const std::size_t aligned = (total + alignment - 1) / alignment * alignment;
    if (aligned > std::numeric_limits<std::size_t>::max() - bytes) {
      if (error_msg != nullptr) {
        *error_msg = "Q8_0_ROCMFPX repack buffer size overflows";
      }
      return nullptr;
    }
    offsets[i] = aligned;
    new_bytes[i] = bytes;
    total = aligned + bytes;
  }
  if (total == 0) {
    if (error_msg != nullptr) {
      *error_msg = "Q8_0_ROCMFPX repack buffer is empty";
    }
    return nullptr;
  }

  void* buffer = mmap(nullptr, total, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (buffer == MAP_FAILED) {
    if (error_msg != nullptr) {
      *error_msg = "Failed to allocate Q8_0_ROCMFPX repack buffer";
    }
    return nullptr;
  }
  (void)madvise(buffer, total, MADV_HUGEPAGE);

  const long page_size = ::sysconf(_SC_PAGESIZE);
  const auto page = page_size > 0 ? static_cast<std::size_t>(page_size)
                                  : static_cast<std::size_t>(4096);
  std::atomic<std::size_t> next{0};
  auto repack_one = [&](std::size_t index) {
    const auto& tensor = base->tensors_[index];
    auto* dst = static_cast<std::uint8_t*>(buffer) + offsets[index];
    if (tensor.type == GgmlType::kQ8_0_ROCMFPX) {
      quant::RepackQ8_0_ROCMFPXToQ8_0(tensor.data, dst, blocks[index]);
    } else if (tensor.size_bytes != 0) {
      std::memcpy(dst, tensor.data, tensor.size_bytes);
    }
    // The repacked copy now owns these bytes. Drop the source pages so the
    // file-backed resident set does not double while the base stays alive in
    // shards_. Errors are ignored: memory images are not mappings.
    const auto begin = reinterpret_cast<std::uintptr_t>(tensor.data);
    const auto inner_begin = (begin + page - 1) / page * page;
    const auto inner_end = (begin + tensor.size_bytes) / page * page;
    if (inner_end > inner_begin) {
      (void)madvise(reinterpret_cast<void*>(inner_begin),
                    inner_end - inner_begin, MADV_DONTNEED);
    }
  };
  auto worker = [&] {
    while (true) {
      const std::size_t index = next.fetch_add(1, std::memory_order_relaxed);
      if (index >= count) {
        break;
      }
      repack_one(index);
    }
  };
  {
    std::vector<std::thread> workers;
    const std::size_t worker_count = std::min<std::size_t>(16, count);
    for (std::size_t i = 1; i < worker_count; ++i) {
      workers.emplace_back(worker);
    }
    worker();
    for (auto& thread : workers) {
      thread.join();
    }
  }
  if (mprotect(buffer, total, PROT_READ) != 0) {
    const int saved = errno;
    munmap(buffer, total);
    if (error_msg != nullptr) {
      *error_msg = "Failed to seal Q8_0_ROCMFPX repack buffer: " +
                   std::string(std::strerror(saved));
    }
    return nullptr;
  }

  auto repacked = std::unique_ptr<GgufReader>(new GgufReader());
  repacked->version_ = base->version_;
  repacked->alignment_ = base->alignment_;
  repacked->metadata_ = base->metadata_;
  repacked->tensors_ = base->tensors_;
  repacked->tensor_index_ = base->tensor_index_;
  for (std::size_t i = 0; i < count; ++i) {
    auto& tensor = repacked->tensors_[i];
    tensor.data = static_cast<const std::uint8_t*>(buffer) + offsets[i];
    tensor.offset = static_cast<std::uint64_t>(offsets[i]);
    if (tensor.type == GgmlType::kQ8_0_ROCMFPX) {
      tensor.type = GgmlType::kQ8_0;
      tensor.size_bytes = new_bytes[i];
    }
  }
  repacked->data_ = static_cast<const std::uint8_t*>(buffer);
  repacked->size_ = total;
  repacked->fd_ = -1;
  repacked->anon_addr_ = buffer;
  repacked->anon_size_ = total;
  repacked->mapped_regions_.push_back(
      {repacked->data_, total, -1, /*anonymous=*/true});
  repacked->identity_regions_ = base->identity_regions_.empty()
                                    ? base->mapped_regions_
                                    : base->identity_regions_;
  repacked->rocmfpx_repacked_ = true;
  repacked->shards_.push_back(std::move(base));
  std::fprintf(stderr,
               "rocmfpx: repacked %zu Q8_0_ROCMFPX tensors to Q8_0 "
               "(%.2f GiB in memory)\n",
               repack_count,
               static_cast<double>(total) / (1024.0 * 1024.0 * 1024.0));
  return repacked;
}

namespace {

// qwen35moe expert tensor basenames: the routed experts (one 3-D tensor per
// role) and the shared expert (2-D). The slot order matches the log line.
struct QwenMoeExpertRole {
  std::string_view basename;
  bool shared;
  int slot;  // 0 gate, 1 up, 2 down
};
constexpr QwenMoeExpertRole kQwenMoeExpertTensors[] = {
    {"ffn_gate_exps.weight", false, 0}, {"ffn_up_exps.weight", false, 1},
    {"ffn_down_exps.weight", false, 2}, {"ffn_gate_shexp.weight", true, 0},
    {"ffn_up_shexp.weight", true, 1},   {"ffn_down_shexp.weight", true, 2},
};

// "blk.<digits>.<basename>" of a qwen35moe expert tensor, else nullopt.
std::optional<QwenMoeExpertRole> QwenMoeExpertName(std::string_view name) {
  constexpr std::string_view kPrefix = "blk.";
  if (!name.starts_with(kPrefix)) {
    return std::nullopt;
  }
  const std::size_t dot = name.find('.', kPrefix.size());
  if (dot == std::string_view::npos || dot == kPrefix.size() ||
      dot + 1 >= name.size()) {
    return std::nullopt;
  }
  for (std::size_t i = kPrefix.size(); i < dot; ++i) {
    if (name[i] < '0' || name[i] > '9') {
      return std::nullopt;
    }
  }
  const std::string_view basename = name.substr(dot + 1);
  for (const auto& role : kQwenMoeExpertTensors) {
    if (basename == role.basename) {
      return role;
    }
  }
  return std::nullopt;
}

// The types of the two expert type mixes the qwen35moe expert kernels
// execute (the BindKatMoe audit): the ROCmFP4 rule takes the FP4 pair on
// every expert tensor, and the moe_kquant rule takes {Q4_K,Q5_K,Q6_K,Q8_0}
// on the routed experts (gate.type == up.type) with Q8_0 shared experts.
// Whether a type is kernel-taken is a property of the whole mix, so the
// plan below decides per block, never per tensor.
bool QwenMoeFp4Type(GgmlType type) noexcept {
  return type == GgmlType::kQ4_0_ROCMFP4 ||
         type == GgmlType::kQ4_0_ROCMFP4_FAST;
}

bool QwenMoeKQuantType(GgmlType type) noexcept {
  return type == GgmlType::kQ4_K || type == GgmlType::kQ5_K ||
         type == GgmlType::kQ6_K || type == GgmlType::kQ8_0;
}

// The types the host dequantizers (quant/ggml_dequant.*) read row-wise,
// plus the plain float layouts. Q8_0_ROCMFPX is excluded on purpose: it
// keeps its own lossless repack above.
bool QwenMoeExpertReencodeReadable(GgmlType type) noexcept {
  switch (type) {
    case GgmlType::kF32:
    case GgmlType::kF16:
    case GgmlType::kBF16:
    case GgmlType::kQ4_0:
    case GgmlType::kQ4_1:
    case GgmlType::kQ5_0:
    case GgmlType::kQ8_0:
    case GgmlType::kQ3_K:
    case GgmlType::kQ4_K:
    case GgmlType::kQ5_K:
    case GgmlType::kQ6_K:
    case GgmlType::kQ8_K:
    case GgmlType::kIQ4_NL:
    case GgmlType::kIQ4_XS:
    case GgmlType::kIQ3_S:
    case GgmlType::kQ4_0_ROCMFP4:
    case GgmlType::kQ4_0_ROCMFP4_FAST:
      return true;
    default:
      return false;
  }
}

// Reads one row of any re-encodable type. `k` must be the row length the
// type's blocks divide (the bind audit enforces the same alignment). The
// dispatcher in quant/ggml_dequant.* does the reading; the allow list above
// decides which types may come here at all.
void DequantizeQwenMoeExpertRow(GgmlType type, const void* src, float* dst,
                                std::size_t k) noexcept {
  if (!quant::DequantizeRow(type, src, dst, k)) {
    return;  // unreachable: the plan only holds readable types
  }
}

// The experts of one layer, one name per tensor of the group.
template<std::size_t N>
std::vector<std::array<const GgufTensorInfo*, N>> ExpertGroups(
    const GgufReader& reader, const std::array<std::string_view, N>& names) {
  std::vector<std::array<const GgufTensorInfo*, N>> groups;
  for (const auto& tensor : reader.GetTensors()) {
    const std::string_view name = tensor.name;
    if (!name.starts_with("blk.") || !name.ends_with(names[0])) {
      continue;
    }
    const std::string block(name.substr(0, name.size() - names[0].size()));
    std::array<const GgufTensorInfo*, N> group{&tensor};
    for (std::size_t i = 1; i < N; ++i) {
      group[i] = reader.FindTensor(block + std::string(names[i]));
    }
    if (std::find(group.begin(), group.end(), nullptr) == group.end()) {
      groups.push_back(group);
    }
  }
  return groups;
}

// Flint's expert kernels take a layer whose three matrices are one ROCmFP4 type
// or all {Q4_K, Q5_K, Q6_K, Q8_0} with one type for gate and up (the audit in
// src/models/qwen/weights.cpp). What a file holds beside that goes to Q8_0.
void PlanFlintExperts(const GgufReader& reader,
                      std::vector<GgufReader::QwenMoeExpertReencode>* plan) {
  for (const auto& group :
       ExpertGroups<3>(reader, {".ffn_gate_exps.weight", ".ffn_up_exps.weight",
                                ".ffn_down_exps.weight"})) {
    const GgmlType gate = group[0]->type;
    const GgmlType up = group[1]->type;
    const GgmlType down = group[2]->type;
    if (QwenMoeFp4Type(gate) && gate == up && up == down) {
      continue;
    }
    std::array<bool, 3> reencode{!QwenMoeKQuantType(gate),
                                 !QwenMoeKQuantType(up),
                                 !QwenMoeKQuantType(down)};
    if (reencode[0] || reencode[1] || gate != up) {
      reencode[0] = gate != GgmlType::kQ8_0;
      reencode[1] = up != GgmlType::kQ8_0;
    }
    for (std::size_t i = 0; i < 3; ++i) {
      if (reencode[i] && QwenMoeExpertReencodeReadable(group[i]->type)) {
        plan->push_back({group[i]->name, group[i]->type});
      }
    }
  }
}

// Gemma 4 joins gate and up in one tensor; its kernels take both tensors of a
// layer in one ROCmFP4 type or in 8 bits.
void PlanGemma4Experts(const GgufReader& reader,
                       std::vector<GgufReader::QwenMoeExpertReencode>* plan) {
  for (const auto& group : ExpertGroups<2>(
           reader, {".ffn_gate_up_exps.weight", ".ffn_down_exps.weight"})) {
    const GgmlType type = group[0]->type;
    if (type == group[1]->type &&
        (QwenMoeFp4Type(type) || type == GgmlType::kQ8_0 ||
         type == GgmlType::kQ8_0_ROCMFPX)) {
      continue;
    }
    for (const GgufTensorInfo* tensor : group) {
      if (tensor->type != GgmlType::kQ8_0 &&
          QwenMoeExpertReencodeReadable(tensor->type)) {
        plan->push_back({tensor->name, tensor->type});
      }
    }
  }
}

}  // namespace

std::vector<GgufReader::QwenMoeExpertReencode>
GgufReader::QwenMoeExpertReencodePlan(const GgufReader& reader) {
  std::vector<QwenMoeExpertReencode> plan;
  const auto arch = reader.GetMetadataString("general.architecture");
  if (!arch.has_value()) {
    return plan;
  }
  if (IsModelFamily(*arch, ModelFamilyId::kFlint)) {
    PlanFlintExperts(reader, &plan);
    return plan;
  }
  if (IsModelFamily(*arch, ModelFamilyId::kGemma4)) {
    PlanGemma4Experts(reader, &plan);
    return plan;
  }
  if (!IsModelFamily(*arch, ModelFamilyId::kQwen35Moe)) {
    return plan;
  }
  // The six expert tensors of one block: [routed gate, up, down | shared
  // gate, up, down]. A block without all six is left alone; the bind audit
  // refuses it with its own message.
  struct Block {
    const GgufTensorInfo* tensor[6] = {};
  };
  std::map<std::string_view, Block> blocks;
  for (const auto& tensor : reader.tensors_) {
    const auto role = QwenMoeExpertName(tensor.name);
    if (!role.has_value()) {
      continue;
    }
    const std::size_t dot = tensor.name.find('.', 4);
    const std::string_view block = tensor.name.substr(4, dot - 4);
    blocks[block].tensor[static_cast<std::size_t>(role->shared ? 3 : 0) +
                         static_cast<std::size_t>(role->slot)] = &tensor;
  }
  for (const auto& [name, block] : blocks) {
    if (std::any_of(std::begin(block.tensor), std::end(block.tensor),
                    [](const GgufTensorInfo* t) { return t == nullptr; })) {
      continue;
    }
    const auto type = [&block](std::size_t i) { return block.tensor[i]->type; };
    // A mix the kernels already execute takes exactly the old path.
    if ((QwenMoeFp4Type(type(0)) && QwenMoeFp4Type(type(1)) &&
         QwenMoeFp4Type(type(2)) && QwenMoeFp4Type(type(3)) &&
         QwenMoeFp4Type(type(4)) && QwenMoeFp4Type(type(5))) ||
        (QwenMoeKQuantType(type(0)) && QwenMoeKQuantType(type(1)) &&
         QwenMoeKQuantType(type(2)) && type(0) == type(1) &&
         type(3) == GgmlType::kQ8_0 && type(4) == GgmlType::kQ8_0 &&
         type(5) == GgmlType::kQ8_0)) {
      continue;
    }
    // Otherwise the only mix Q8_0 re-encoding can reach is the K-quant
    // rule: routed experts all in {Q4_K,Q5_K,Q6_K,Q8_0} with
    // gate.type == up.type, shared experts Q8_0. Re-encode exactly what
    // that needs; a type no host dequantizer reads stays for the audit to
    // refuse (fail closed).
    bool reencode[6] = {};
    const auto projected = [&](std::size_t i) {
      return reencode[i] ? GgmlType::kQ8_0 : type(i);
    };
    for (std::size_t i = 0; i < 3; ++i) {
      reencode[i] =
          !QwenMoeKQuantType(type(i)) && QwenMoeExpertReencodeReadable(type(i));
    }
    if (projected(0) != projected(1)) {
      // The fused gate+up kernel needs one type: the re-encode lifts both
      // sides to Q8_0 when it can read them.
      if (QwenMoeExpertReencodeReadable(type(0))) {
        reencode[0] = true;
      }
      if (QwenMoeExpertReencodeReadable(type(1))) {
        reencode[1] = true;
      }
    }
    for (std::size_t i = 3; i < 6; ++i) {
      reencode[i] =
          type(i) != GgmlType::kQ8_0 && QwenMoeExpertReencodeReadable(type(i));
    }
    for (std::size_t i = 0; i < 6; ++i) {
      if (reencode[i]) {
        plan.push_back({block.tensor[i]->name, type(i)});
      }
    }
  }
  return plan;
}

std::unique_ptr<GgufReader> GgufReader::RepackQwenMoeExperts(
    std::unique_ptr<GgufReader> base, std::string* error_msg) {
  if (base == nullptr) {
    return nullptr;
  }
  const auto plan = QwenMoeExpertReencodePlan(*base);
  if (plan.empty()) {
    return base;
  }

  struct Target {
    std::size_t index = 0;  // into base->tensors_
    std::uint64_t row_elements = 0;
    std::uint64_t rows = 0;
    std::size_t src_row_bytes = 0;
    std::size_t dst_row_bytes = 0;
    std::size_t offset = 0;  // into the anonymous buffer
    std::size_t bytes = 0;
  };
  std::vector<Target> targets;
  targets.reserve(plan.size());
  const auto fail = [error_msg](const char* message) {
    if (error_msg != nullptr) {
      *error_msg = message;
    }
    return nullptr;
  };

  const std::size_t alignment =
      base->alignment_ != 0 ? static_cast<std::size_t>(base->alignment_) : 32;
  std::size_t total = 0;
  for (const auto& item : plan) {
    const auto found = base->tensor_index_.find(item.name);
    if (found == base->tensor_index_.end()) {
      return fail("qwen35moe expert re-encode lost a planned tensor");
    }
    const auto& tensor = base->tensors_[found->second];
    if (tensor.dimensions.empty() || tensor.data == nullptr) {
      continue;  // the bind audit refuses it with its own message
    }
    const std::uint64_t row_elements = tensor.dimensions[0];
    const std::uint64_t elements = tensor.ElementCount();
    if (row_elements == 0 || elements % row_elements != 0) {
      continue;
    }
    const std::size_t dst_row_bytes =
        quant::QuantizedRowBytes(GgmlType::kQ8_0, row_elements);
    const std::size_t src_row_bytes =
        quant::EncodedSizeBytes(tensor.type, row_elements);
    if (dst_row_bytes == 0 || src_row_bytes == 0) {
      continue;  // not block aligned for Q8_0; the audit refuses it
    }
    const std::uint64_t rows = elements / row_elements;
    if (rows > std::numeric_limits<std::size_t>::max() / dst_row_bytes) {
      return fail("qwen35moe expert re-encode size overflows");
    }
    const std::size_t bytes = static_cast<std::size_t>(rows) * dst_row_bytes;
    const std::size_t offset = (total + alignment - 1) / alignment * alignment;
    if (offset > std::numeric_limits<std::size_t>::max() - bytes) {
      return fail("qwen35moe expert re-encode buffer size overflows");
    }
    targets.push_back({found->second, row_elements, rows, src_row_bytes,
                       dst_row_bytes, offset, bytes});
    total = offset + bytes;
  }
  if (targets.empty()) {
    return base;
  }

  void* buffer = mmap(nullptr, total, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (buffer == MAP_FAILED) {
    return fail("Failed to allocate the qwen35moe expert re-encode buffer");
  }
  (void)madvise(buffer, total, MADV_HUGEPAGE);

  // Row chunks of every target in one work queue, so the encode cannot
  // finish with one tensor idle. Rows are independent.
  struct Span {
    std::size_t target = 0;
    std::uint64_t row = 0;
    std::uint64_t rows = 0;
  };
  std::vector<Span> spans;
  for (std::size_t t = 0; t < targets.size(); ++t) {
    const std::uint64_t rows = targets[t].rows;
    for (std::uint64_t start = 0; start < rows; start += 2048) {
      spans.push_back({t, start, std::min<std::uint64_t>(2048, rows - start)});
    }
  }
  std::uint64_t widest_row = 0;
  for (const auto& target : targets) {
    widest_row = std::max<std::uint64_t>(widest_row, target.row_elements);
  }
  std::atomic<std::size_t> next{0};
  const auto worker = [&] {
    std::vector<float> row(static_cast<std::size_t>(widest_row));
    while (true) {
      const std::size_t index = next.fetch_add(1, std::memory_order_relaxed);
      if (index >= spans.size()) {
        return;
      }
      const auto& span = spans[index];
      const auto& target = targets[span.target];
      const auto& tensor = base->tensors_[target.index];
      const auto* source =
          static_cast<const std::uint8_t*>(tensor.data) +
          static_cast<std::size_t>(span.row) * target.src_row_bytes;
      auto* destination =
          static_cast<std::uint8_t*>(buffer) + target.offset +
          static_cast<std::size_t>(span.row) * target.dst_row_bytes;
      for (std::uint64_t r = 0; r < span.rows; ++r) {
        DequantizeQwenMoeExpertRow(
            tensor.type, source + r * target.src_row_bytes, row.data(),
            static_cast<std::size_t>(target.row_elements));
        quant::QuantizeQ8_0(row.data(), destination + r * target.dst_row_bytes,
                            static_cast<std::size_t>(target.row_elements));
      }
    }
  };
  {
    std::vector<std::thread> threads;
    const std::size_t worker_count = std::min<std::size_t>(
        {16, spans.size(), std::max(1U, std::thread::hardware_concurrency())});
    for (std::size_t i = 1; i < worker_count; ++i) {
      threads.emplace_back(worker);
    }
    worker();
    for (auto& thread : threads) {
      thread.join();
    }
  }
  if (mprotect(buffer, total, PROT_READ) != 0) {
    const int saved = errno;
    munmap(buffer, total);
    if (error_msg != nullptr) {
      *error_msg = std::string(
                       "Failed to seal the qwen35moe expert "
                       "re-encode buffer: ") +
                   std::strerror(saved);
    }
    return nullptr;
  }

  auto repacked = std::unique_ptr<GgufReader>(new GgufReader());
  repacked->version_ = base->version_;
  repacked->alignment_ = base->alignment_;
  repacked->metadata_ = base->metadata_;
  repacked->tensors_ = base->tensors_;
  repacked->tensor_index_ = base->tensor_index_;
  // Unchanged tensors keep their bytes in the base regions (the base reader
  // stays alive in shards_); only the re-encoded experts move to the
  // anonymous region, so the loader registers it in place like a repack.
  repacked->mapped_regions_ = base->mapped_regions_;
  repacked->mapped_regions_.push_back({buffer, total, -1, /*anonymous=*/true});
  repacked->identity_regions_ = base->identity_regions_.empty()
                                    ? base->mapped_regions_
                                    : base->identity_regions_;
  std::map<std::string, std::array<std::string, 3>> groups;
  for (const auto& target : targets) {
    auto& tensor = repacked->tensors_[target.index];
    tensor.data = static_cast<const std::uint8_t*>(buffer) + target.offset;
    tensor.type = GgmlType::kQ8_0;
    tensor.size_bytes = target.bytes;
    tensor.offset = static_cast<std::uint64_t>(target.offset);
    const auto& name = tensor.name;
    const auto role = QwenMoeExpertName(name);
    const std::size_t dot = name.find('.', 4);
    const std::string block(name.substr(4, dot - 4));
    const bool shared = role.has_value() && role->shared;
    const std::string key = block + (shared ? " shared" : " routed");
    // Gemma 4's joined gate and up matrix has no slot of its own.
    groups[key][role.has_value() ? static_cast<std::size_t>(role->slot) : 0] =
        std::string(ToString(base->tensors_[target.index].type));
  }
  repacked->anon_addr_ = buffer;
  repacked->anon_size_ = total;
  repacked->shards_.push_back(std::move(base));
  // One line per re-encoded tensor group (a block's routed or shared side).
  static constexpr const char* kSlotNames[3] = {"gate=", "up=", "down="};
  for (const auto& [key, slots] : groups) {
    const std::size_t space = key.find(' ');
    std::string line;
    for (std::size_t slot = 0; slot < slots.size(); ++slot) {
      if (slots[slot].empty()) {
        continue;
      }
      if (!line.empty()) {
        line += " ";
      }
      line += kSlotNames[slot] + slots[slot];
    }
    std::fprintf(stderr, "%s: blk.%s %s experts re-encoded to Q8_0 (%s)\n",
                 std::string(repacked->GetMetadataString("general.architecture")
                                 .value_or("model"))
                     .c_str(),
                 key.substr(0, space).c_str(), key.substr(space + 1).c_str(),
                 line.c_str());
  }
  return repacked;
}

std::unique_ptr<GgufReader> GgufReader::WidenRouters(
    std::unique_ptr<GgufReader> base, std::string* error_msg) {
  if (base == nullptr) {
    return nullptr;
  }
  std::vector<std::size_t> routers;
  std::size_t total = 0;
  for (std::size_t i = 0; i < base->tensors_.size(); ++i) {
    const auto& tensor = base->tensors_[i];
    if (tensor.name.ends_with(".ffn_gate_inp.weight") &&
        (tensor.type == GgmlType::kBF16 || tensor.type == GgmlType::kF16) &&
        tensor.data != nullptr && !tensor.dimensions.empty()) {
      routers.push_back(i);
      total += static_cast<std::size_t>(tensor.ElementCount()) * sizeof(float);
    }
  }
  if (routers.empty()) {
    return base;
  }
  void* const buffer = mmap(nullptr, total, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (buffer == MAP_FAILED) {
    if (error_msg != nullptr) {
      *error_msg = "Failed to allocate the router buffer";
    }
    return nullptr;
  }
  auto widened = std::unique_ptr<GgufReader>(new GgufReader());
  widened->version_ = base->version_;
  widened->alignment_ = base->alignment_;
  widened->metadata_ = base->metadata_;
  widened->tensors_ = base->tensors_;
  widened->tensor_index_ = base->tensor_index_;
  widened->mapped_regions_ = base->mapped_regions_;
  widened->mapped_regions_.push_back({buffer, total, -1, /*anonymous=*/true});
  widened->identity_regions_ = base->identity_regions_.empty()
                                   ? base->mapped_regions_
                                   : base->identity_regions_;
  std::size_t offset = 0;
  for (const std::size_t i : routers) {
    auto& tensor = widened->tensors_[i];
    const auto elements = static_cast<std::size_t>(tensor.ElementCount());
    auto* const out = static_cast<std::uint8_t*>(buffer) + offset;
    DequantizeQwenMoeExpertRow(tensor.type, tensor.data,
                               reinterpret_cast<float*>(out), elements);
    tensor.data = out;
    tensor.type = GgmlType::kF32;
    tensor.size_bytes = elements * sizeof(float);
    tensor.offset = static_cast<std::uint64_t>(offset);
    offset += elements * sizeof(float);
  }
  widened->anon_addr_ = buffer;
  widened->anon_size_ = total;
  widened->shards_.push_back(std::move(base));
  return widened;
}

std::optional<GgmlType> GgufReader::ConversionTarget(
    GgmlType from, std::span<const GgmlType> accepted) {
  const auto has = [&](GgmlType type) {
    return std::find(accepted.begin(), accepted.end(), type) != accepted.end();
  };
  if (has(from)) {
    return std::nullopt;
  }
  if (!quant::CanDequantize(from)) {
    return std::nullopt;
  }
  if (has(GgmlType::kQ8_0)) {
    return GgmlType::kQ8_0;
  }
  if (has(GgmlType::kBF16)) {
    return GgmlType::kBF16;
  }
  if (has(GgmlType::kF16)) {
    return GgmlType::kF16;
  }
  if (has(GgmlType::kF32)) {
    return GgmlType::kF32;
  }
  return std::nullopt;
}

namespace {

// float -> BF16, round to nearest even. Non-finite inputs stay non-finite:
// the bias keeps the exponent bits, so infinities and NaNs map to an
// infinity or NaN of the same sign.
std::uint16_t FloatToBf16(float value) noexcept {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7FFF + ((bits >> 16) & 1);
  return static_cast<std::uint16_t>(bits >> 16);
}

}  // namespace

bool GgufReader::ConversionFits(std::size_t total,
                                std::optional<std::uint64_t> available) {
  if (!available.has_value()) {
    return true;
  }
  constexpr std::uint64_t kHeadroom = std::uint64_t{2} << 30;
  if (total > *available) {
    return false;
  }
  return kHeadroom <= *available - total;
}

int GgufReader::ReserveInPieces(
    std::size_t total,
    const std::function<int(std::size_t, std::size_t)>& reserve,
    const std::function<void()>& wait, int retries) {
  constexpr std::size_t kPiece = std::size_t{256} << 20;
  for (std::size_t offset = 0; offset < total;) {
    const std::size_t length = std::min(kPiece, total - offset);
    int error = reserve(offset, length);
    for (int again = 0; error != 0; error = reserve(offset, length)) {
      if (error == EINTR) {
        continue;
      }
      if ((error != ENOMEM && error != ENOSPC) || again == retries) {
        return error;
      }
      ++again;
      wait();
    }
    offset += length;
  }
  return 0;
}

std::unique_ptr<GgufReader> GgufReader::ConvertTensors(
    std::unique_ptr<GgufReader> base, std::span<const TensorConversion> list,
    std::string* error_msg) {
  if (base == nullptr) {
    return nullptr;
  }
  const auto fail = [&](const std::string& message) {
    if (error_msg != nullptr) {
      *error_msg = message;
    }
    return nullptr;
  };
  struct Target {
    std::size_t index = 0;  // into base->tensors_
    GgmlType from = GgmlType::kF32;
    GgmlType to = GgmlType::kF32;
    std::uint64_t row_elements = 0;
    std::uint64_t rows = 0;
    std::size_t src_row_bytes = 0;
    std::size_t dst_row_bytes = 0;
    std::size_t offset = 0;  // into the converted region
    std::size_t bytes = 0;
  };
  std::vector<Target> targets;
  targets.reserve(list.size());
  const std::size_t alignment =
      base->alignment_ != 0 ? static_cast<std::size_t>(base->alignment_) : 32;
  std::size_t total = 0;
  for (const auto& item : list) {
    if (!item.packed16 && item.to != GgmlType::kQ8_0 &&
        item.to != GgmlType::kBF16 && item.to != GgmlType::kF16 &&
        item.to != GgmlType::kF32) {
      return fail("cannot convert tensor " + item.name +
                  " to unsupported target " + std::string(ToString(item.to)));
    }
    const auto found = base->tensor_index_.find(std::string_view(item.name));
    if (found == base->tensor_index_.end()) {
      return fail("tensor to convert is missing: " + item.name);
    }
    const auto& tensor = base->tensors_[found->second];
    if (item.packed16 &&
        (tensor.type != item.to || !quant::Packed16Takes(tensor.type))) {
      return fail("unsupported packed tensor " + item.name);
    }
    if (tensor.type == item.to && (!item.packed16 || tensor.packed16)) {
      continue;  // already in the target type: nothing to do
    }
    if (std::any_of(targets.begin(), targets.end(), [&](const Target& t) {
          return t.index == found->second;
        })) {
      continue;  // first entry wins; a repeated name converts once
    }
    if (!quant::CanDequantize(tensor.type)) {
      return fail("cannot convert tensor " + std::string(tensor.name) +
                  ": no host reader for " + std::string(ToString(tensor.type)));
    }
    if (tensor.dimensions.empty() || tensor.data == nullptr) {
      return fail("cannot convert tensor " + std::string(tensor.name) +
                  ": it has no data");
    }
    const std::uint64_t row_elements = tensor.dimensions[0];
    const std::uint64_t elements = tensor.ElementCount();
    if (row_elements == 0 || elements % row_elements != 0) {
      return fail("cannot convert tensor " + std::string(tensor.name) +
                  ": it is not a whole number of rows");
    }
    const std::size_t src_row_bytes =
        quant::EncodedSizeBytes(tensor.type, row_elements);
    std::size_t dst_row_bytes = 0;
    if (item.packed16) {
      dst_row_bytes = quant::Packed16RowBytes(row_elements);
    } else if (item.to == GgmlType::kQ8_0) {
      dst_row_bytes = quant::QuantizedRowBytes(GgmlType::kQ8_0, row_elements);
    } else if (item.to == GgmlType::kF32) {
      dst_row_bytes = static_cast<std::size_t>(row_elements) * sizeof(float);
    } else {
      dst_row_bytes =
          static_cast<std::size_t>(row_elements) * sizeof(std::uint16_t);
    }
    if (src_row_bytes == 0 || dst_row_bytes == 0) {
      return fail("cannot convert tensor " + std::string(tensor.name) +
                  ": it is not a whole number of blocks");
    }
    const std::uint64_t rows = elements / row_elements;
    // A truncated file may claim rows the mapping does not hold (plan mode
    // passes such tensors when SizeBytes of the stored type is 0). Reading
    // behind the mapping faults, so the source extent must lie whole inside
    // one mapped region.
    bool source_inside = false;
    if (rows <= std::numeric_limits<std::uint64_t>::max() /
                    static_cast<std::uint64_t>(src_row_bytes)) {
      const auto src_bytes = static_cast<std::uint64_t>(rows) *
                             static_cast<std::uint64_t>(src_row_bytes);
      const auto begin = reinterpret_cast<std::uintptr_t>(tensor.data);
      for (const auto& region : base->mapped_regions_) {
        const auto region_begin = reinterpret_cast<std::uintptr_t>(region.data);
        if (begin >= region_begin && begin - region_begin <= region.size &&
            src_bytes <= static_cast<std::uint64_t>(region.size -
                                                    (begin - region_begin))) {
          source_inside = true;
          break;
        }
      }
    }
    if (!source_inside) {
      return fail("tensor " + std::string(tensor.name) + " is truncated");
    }
    if (rows > std::numeric_limits<std::size_t>::max() / dst_row_bytes) {
      return fail("tensor conversion size overflows: " +
                  std::string(tensor.name));
    }
    const std::size_t bytes = static_cast<std::size_t>(rows) * dst_row_bytes;
    const std::size_t offset = (total + alignment - 1) / alignment * alignment;
    if (offset > std::numeric_limits<std::size_t>::max() - bytes) {
      return fail("tensor conversion buffer size overflows");
    }
    targets.push_back({found->second, tensor.type, item.to, row_elements, rows,
                       src_row_bytes, dst_row_bytes, offset, bytes});
    total = offset + bytes;
  }
  if (targets.empty()) {
    return base;
  }
  // A memfd has no size limit of its own, and the first write past the free
  // memory would kill the process. Refuse up front when the converted bytes
  // plus headroom do not fit the memory MemAvailable reports without free
  // CMA; the reservation below stays behind this as the second line of
  // defense. Zero means unknown: go on, like nullopt.
  const auto no_room = [&](std::uint64_t free_bytes) {
    char text[96];
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    std::snprintf(text, sizeof(text), ": %.1f GiB needed, %.1f GiB free",
                  static_cast<double>(total) / kGiB,
                  static_cast<double>(free_bytes) / kGiB);
    return fail("not enough memory to convert " +
                std::to_string(targets.size()) + " tensors" + text +
                "; use a file in a native type");
  };
  {
    const std::uint64_t host_available = HostAvailableBytes();
    const std::optional<std::uint64_t> available =
        host_available == 0 ? std::nullopt
                            : std::optional<std::uint64_t>(host_available);
    if (!ConversionFits(total, available)) {
      return no_room(host_available);
    }
  }

  // The stager reads every shard through a file descriptor (WeightUpload
  // refuses descriptor-less regions), so the converted region is backed by
  // a memfd, not by an anonymous mapping.
  const int fd = static_cast<int>(
      syscall(SYS_memfd_create, "superroc-converted", MFD_CLOEXEC));
  if (fd < 0) {
    return fail("Failed to back the tensor conversion buffer: " +
                std::string(std::strerror(errno)));
  }
  if (ftruncate(fd, static_cast<off_t>(total)) != 0) {
    const int saved = errno;
    close(fd);
    return fail("Failed to size the tensor conversion buffer: " +
                std::string(std::strerror(saved)));
  }
  // Reserve the pages up front: ftruncate of a memfd always succeeds, and
  // the first write past the free memory would kill the process.
  const int reserved = ReserveInPieces(
      total,
      [fd](std::size_t offset, std::size_t length) {
        return fallocate(fd, 0, static_cast<off_t>(offset),
                         static_cast<off_t>(length)) == 0
                   ? 0
                   : errno;
      },
      [] { std::this_thread::sleep_for(std::chrono::milliseconds(50)); });
  if (reserved != 0) {
    close(fd);
    if (reserved == ENOMEM || reserved == ENOSPC) {
      return no_room(HostAvailableBytes());
    }
    return fail("could not reserve memory to convert tensors: " +
                std::string(std::strerror(reserved)));
  }
  void* buffer =
      mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (buffer == MAP_FAILED) {
    const int saved = errno;
    close(fd);
    return fail("Failed to allocate the tensor conversion buffer: " +
                std::string(std::strerror(saved)));
  }
  (void)madvise(buffer, total, MADV_HUGEPAGE);

  // Row chunks of every target in one work queue, so the conversion cannot
  // finish with one tensor idle. Rows are independent.
  struct Span {
    std::size_t target = 0;
    std::uint64_t row = 0;
    std::uint64_t rows = 0;
  };
  std::vector<Span> spans;
  for (std::size_t t = 0; t < targets.size(); ++t) {
    const std::uint64_t rows = targets[t].rows;
    for (std::uint64_t start = 0; start < rows; start += 2048) {
      spans.push_back({t, start, std::min<std::uint64_t>(2048, rows - start)});
    }
  }
  std::uint64_t widest_row = 0;
  for (const auto& target : targets) {
    widest_row = std::max<std::uint64_t>(widest_row, target.row_elements);
  }
  std::atomic<bool> convert_failed{false};
  std::atomic<std::size_t> next{0};
  const auto worker = [&] {
    std::vector<float> row(static_cast<std::size_t>(widest_row));
    while (true) {
      const std::size_t index = next.fetch_add(1, std::memory_order_relaxed);
      if (index >= spans.size()) {
        return;
      }
      const auto& span = spans[index];
      const auto& target = targets[span.target];
      const auto& tensor = base->tensors_[target.index];
      const auto* source =
          static_cast<const std::uint8_t*>(tensor.data) +
          static_cast<std::size_t>(span.row) * target.src_row_bytes;
      auto* destination =
          static_cast<std::uint8_t*>(buffer) + target.offset +
          static_cast<std::size_t>(span.row) * target.dst_row_bytes;
      for (std::uint64_t r = 0; r < span.rows; ++r) {
        const void* src_row = source + r * target.src_row_bytes;
        if (target.from == target.to) {
          quant::Packed16FromRow(target.from, src_row,
                                 destination + r * target.dst_row_bytes,
                                 target.row_elements);
          continue;
        }
        if (target.to == GgmlType::kF32) {
          if (!quant::DequantizeRow(
                  target.from, src_row,
                  reinterpret_cast<float*>(destination +
                                           r * target.dst_row_bytes),
                  static_cast<std::size_t>(target.row_elements))) {
            convert_failed.store(true, std::memory_order_relaxed);
            return;
          }
          continue;
        }
        if (!quant::DequantizeRow(
                target.from, src_row, row.data(),
                static_cast<std::size_t>(target.row_elements))) {
          convert_failed.store(true, std::memory_order_relaxed);
          return;
        }
        void* dst_row = destination + r * target.dst_row_bytes;
        const std::size_t k = static_cast<std::size_t>(target.row_elements);
        if (target.to == GgmlType::kQ8_0) {
          quant::QuantizeQ8_0(row.data(), dst_row, k);
        } else if (target.to == GgmlType::kF16) {
          auto* out = static_cast<std::uint16_t*>(dst_row);
          for (std::size_t i = 0; i < k; ++i) {
            out[i] = quant::FloatToFp16(row[i]);
          }
        } else {
          auto* out = static_cast<std::uint16_t*>(dst_row);
          for (std::size_t i = 0; i < k; ++i) {
            out[i] = FloatToBf16(row[i]);
          }
        }
      }
    }
  };
  {
    std::vector<std::thread> threads;
    const unsigned cores = std::thread::hardware_concurrency();
    const std::size_t worker_count = std::min(
        spans.size(), static_cast<std::size_t>(cores != 0 ? cores : 1));
    for (std::size_t i = 1; i < worker_count; ++i) {
      threads.emplace_back(worker);
    }
    worker();
    for (auto& thread : threads) {
      thread.join();
    }
  }
  if (convert_failed.load(std::memory_order_relaxed)) {
    munmap(buffer, total);
    close(fd);
    return fail("tensor conversion failed while reading a row");
  }
  // The converted copy now owns these bytes. Drop the source pages so the
  // file-backed resident set does not double while the base stays alive in
  // shards_. Converted tensors are never read from the base again, so for
  // memory images this only releases dead pages.
  const long page_size = ::sysconf(_SC_PAGESIZE);
  const auto page = page_size > 0 ? static_cast<std::size_t>(page_size) : 4096;
  for (const auto& target : targets) {
    const auto& tensor = base->tensors_[target.index];
    const auto begin = reinterpret_cast<std::uintptr_t>(tensor.data);
    const auto inner_begin = (begin + page - 1) / page * page;
    const auto inner_end = (begin + tensor.size_bytes) / page * page;
    if (inner_end > inner_begin) {
      (void)madvise(reinterpret_cast<void*>(inner_begin),
                    inner_end - inner_begin, MADV_DONTNEED);
    }
  }
  if (mprotect(buffer, total, PROT_READ) != 0) {
    const int saved = errno;
    munmap(buffer, total);
    close(fd);
    return fail("Failed to seal the tensor conversion buffer: " +
                std::string(std::strerror(saved)));
  }

  auto converted = std::unique_ptr<GgufReader>(new GgufReader());
  converted->version_ = base->version_;
  converted->alignment_ = base->alignment_;
  converted->metadata_ = base->metadata_;
  converted->tensors_ = base->tensors_;
  converted->tensor_index_ = base->tensor_index_;
  // Unchanged tensors keep their bytes in the base regions (the base reader
  // stays alive in shards_); only the converted tensors move to the
  // memfd-backed region, so the stager reads it in place like a shard.
  converted->mapped_regions_ = base->mapped_regions_;
  converted->mapped_regions_.push_back({buffer, total, fd,
                                        /*anonymous=*/false});
  converted->identity_regions_ = base->identity_regions_.empty()
                                     ? base->mapped_regions_
                                     : base->identity_regions_;
  converted->rocmfpx_repacked_ = base->rocmfpx_repacked_;
  for (const auto& target : targets) {
    auto& tensor = converted->tensors_[target.index];
    tensor.data = static_cast<const std::uint8_t*>(buffer) + target.offset;
    tensor.type = target.to;
    tensor.packed16 = target.from == target.to;
    tensor.size_bytes = target.bytes;
    tensor.offset = static_cast<std::uint64_t>(target.offset);
  }
  converted->anon_addr_ = buffer;
  converted->anon_size_ = total;
  converted->converted_fd_ = fd;
  converted->shards_.push_back(std::move(base));
  // One line per load, printed after the bind succeeds (LogConversionLine):
  // a conversion whose bind then fails shows only the bind's error, never
  // this line before it. Record the summary in the returned reader.
  for (const auto& target : targets) {
    converted->converted_lines_.push_back(
        {std::string(converted->tensors_[target.index].name), target.from,
         target.to,
         target.from == target.to
             ? target.bytes - target.rows * target.src_row_bytes
             : 0});
    if (target.from == target.to) {
      total -= target.bytes;
    }
  }
  converted->converted_bytes_ = total;
  return converted;
}

void GgufReader::ReleaseConvertedPages() const {
  if (converted_fd_ < 0 || anon_size_ == 0) {
    return;  // this reader converted nothing: the old path, no-op
  }
  // anon_size_ is the converted region of a reader ConvertTensors returned,
  // mapped from offset 0 of the memfd (the base it converted from stays
  // alive in shards_ with its own mappings). The mapping stays valid, so
  // tensor pointers keep working; only the shmem pages go back. Reads past
  // this point would fault zeros back, so callers must have uploaded every
  // converted byte first. The hole is punched in the file, not the mapping:
  // MADV_REMOVE needs a writable mapping and fails with EACCES once the
  // region is sealed read-only. A failure is ignored; worst case the pages
  // stay resident.
  (void)fallocate(converted_fd_, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, 0,
                  static_cast<off_t>(anon_size_));
}

bool GgufReader::IsConvertedRegion(const GgufMappedRegion& region) const {
  return converted_fd_ >= 0 && region.file_descriptor == converted_fd_;
}

void GgufReader::LogConversionLine() const {
  if (converted_lines_.empty()) {
    return;
  }
  std::size_t packed = 0;
  std::size_t extra = 0;
  std::map<std::string, std::size_t> packed_counts;
  for (const auto& line : converted_lines_) {
    if (line.from == line.to) {
      ++packed;
      extra += line.packed_extra;
      ++packed_counts[std::string(ToString(line.from))];
    }
  }
  if (packed != 0) {
    std::string types;
    for (const auto& [type, count] : packed_counts) {
      if (!types.empty())
        types += ", ";
      types += std::to_string(count) + " x " + type;
    }
    std::fprintf(stderr,
                 "[load] packed %zu tensors for this engine: %s, without loss, "
                 "%.1f GiB more memory.\n",
                 packed, types.c_str(),
                 static_cast<double>(extra) / (1024.0 * 1024.0 * 1024.0));
  }
  const auto converted = converted_lines_.size() - packed;
  if (converted == 0)
    return;
  const bool detail = converted <= 5;
  std::map<std::string, std::size_t> from_counts;
  std::vector<GgmlType> to_order;
  for (const auto& line : converted_lines_) {
    if (line.from == line.to)
      continue;
    if (detail) {
      std::fprintf(stderr, "[load] converted tensor %s: %s -> %s\n",
                   line.name.c_str(), std::string(ToString(line.from)).c_str(),
                   std::string(ToString(line.to)).c_str());
    }
    ++from_counts[std::string(ToString(line.from))];
    if (std::find(to_order.begin(), to_order.end(), line.to) ==
        to_order.end()) {
      to_order.push_back(line.to);
    }
  }
  std::vector<std::pair<std::string, std::size_t>> groups(from_counts.begin(),
                                                          from_counts.end());
  std::sort(groups.begin(), groups.end(), [](const auto& a, const auto& b) {
    return a.second != b.second ? a.second > b.second : a.first < b.first;
  });
  std::string group_text;
  for (const auto& [name, count] : groups) {
    if (!group_text.empty()) {
      group_text += ", ";
    }
    group_text += std::to_string(count) + " x " + name;
  }
  std::string to_text;
  for (const auto to : to_order) {
    if (!to_text.empty()) {
      to_text += ", ";
    }
    to_text += std::string(ToString(to));
  }
  std::fprintf(
      stderr,
      "[load] converted %zu tensors for this engine: %s -> %s, "
      "%.1f GiB more memory. 8 bits keep their quality; a file in a "
      "native type is faster.\n",
      converted, group_text.c_str(), to_text.c_str(),
      static_cast<double>(converted_bytes_) / (1024.0 * 1024.0 * 1024.0));
}

std::unique_ptr<GgufReader> GgufReader::ApplyTensorOverlay(
    std::unique_ptr<GgufReader> base, std::string* error_msg) {
  const char* const overlay_paths =
      ::superroc::core::GetEnv("SUPERROC_TENSOR_OVERLAY");
  if (overlay_paths == nullptr || overlay_paths[0] == '\0') {
    return base;
  }
  // Several files separated by ';'; an empty piece adds nothing. Every file
  // replaces tensors of the model file, and where two files hold the same
  // tensor the later one wins.
  std::vector<std::string> pieces;
  for (const char* begin = overlay_paths;;) {
    const char* const end = std::strchr(begin, ';');
    if (end == nullptr) {
      if (*begin != '\0') {
        pieces.emplace_back(begin);
      }
      break;
    }
    if (end != begin) {
      pieces.emplace_back(begin, end);
    }
    begin = end + 1;
  }
  // Each fitting file keeps a mapping and a file descriptor.
  if (pieces.size() > kMaxOverlayFiles) {
    if (error_msg != nullptr) {
      *error_msg =
          "Too many tensor overlay files: " + std::to_string(pieces.size()) +
          ", at most " + std::to_string(kMaxOverlayFiles);
    }
    return nullptr;
  }
  if (pieces.empty()) {
    return base;
  }
  bool combined = false;
  auto current = std::move(base);
  for (const std::string& piece : pieces) {
    auto overlay = OpenSingleFile(piece, error_msg);
    if (!overlay) {
      return nullptr;
    }
    // Two levels of experts: the only new names an overlay may bring are
    // the low stacks and the place tensor of a block, and a replaced
    // ffn_*_exps.weight may shrink in its third dimension only when the
    // same block brings its place tensor.
    const auto split_block = [](std::string_view name, std::string_view* block,
                                std::string_view* rest) {
      constexpr std::string_view kPrefix = "blk.";
      if (!name.starts_with(kPrefix)) {
        return false;
      }
      const std::size_t dot = name.find('.', kPrefix.size());
      if (dot == std::string_view::npos || dot == kPrefix.size() ||
          dot + 1 >= name.size()) {
        return false;
      }
      for (std::size_t i = kPrefix.size(); i < dot; ++i) {
        if (name[i] < '0' || name[i] > '9') {
          return false;
        }
      }
      *block = name.substr(kPrefix.size(), dot - kPrefix.size());
      *rest = name.substr(dot + 1);
      return true;
    };
    const auto low_rest = [](std::string_view rest) {
      return rest == "ffn_gate_exps_low.weight" ||
             rest == "ffn_up_exps_low.weight" ||
             rest == "ffn_down_exps_low.weight";
    };
    const auto high_rest = [](std::string_view rest) {
      return rest == "ffn_gate_exps.weight" || rest == "ffn_up_exps.weight" ||
             rest == "ffn_down_exps.weight";
    };
    std::vector<std::string> place_blocks;
    for (const auto& tensor : overlay->tensors_) {
      std::string_view block, rest;
      if (split_block(tensor.name, &block, &rest) &&
          rest == "ffn_exps_place.weight") {
        place_blocks.emplace_back(block);
      }
    }
    const auto block_brings_place = [&](std::string_view block) {
      for (const auto& b : place_blocks) {
        if (b == block) {
          return true;
        }
      }
      const std::string name =
          "blk." + std::string(block) + ".ffn_exps_place.weight";
      return current->HasTensor(name);
    };
    std::vector<std::pair<std::size_t, const GgufTensorInfo*>> swaps;
    std::vector<const GgufTensorInfo*> adds;
    for (const auto& tensor : overlay->tensors_) {
      const auto found = current->tensor_index_.find(tensor.name);
      if (found == current->tensor_index_.end()) {
        // A new name is only a two-level expert tensor.
        std::string_view block, rest;
        const bool low = split_block(tensor.name, &block, &rest) &&
                         low_rest(rest) && tensor.dimensions.size() == 3;
        const bool place = split_block(tensor.name, &block, &rest) &&
                           rest == "ffn_exps_place.weight" &&
                           tensor.dimensions.size() == 1;
        if (!low && !place) {
          continue;
        }
        adds.push_back(&tensor);
        continue;
      }
      if (current->tensors_[found->second].dimensions != tensor.dimensions) {
        std::string_view block, rest;
        const auto& base = current->tensors_[found->second];
        const bool shrink = split_block(tensor.name, &block, &rest) &&
                            high_rest(rest) && block_brings_place(block) &&
                            base.dimensions.size() == 3 &&
                            tensor.dimensions.size() == 3 &&
                            tensor.dimensions[0] == base.dimensions[0] &&
                            tensor.dimensions[1] == base.dimensions[1] &&
                            tensor.dimensions[2] < base.dimensions[2];
        if (!shrink) {
          if (error_msg != nullptr) {
            *error_msg = "Overlay tensor has other dimensions: " +
                         std::string(tensor.name);
          }
          return nullptr;
        }
      }
      swaps.emplace_back(found->second, &tensor);
    }
    if (swaps.empty() && adds.empty()) {
      std::fprintf(stderr,
                   "tensor overlay: no fitting tensors in %s, dropped\n",
                   piece.c_str());
      continue;
    }
    // Build one view on the first hit. The original readers own the mappings
    // behind all string views and tensor pointers, including split models.
    if (!combined) {
      auto view = std::unique_ptr<GgufReader>(new GgufReader());
      view->version_ = current->version_;
      view->alignment_ = current->alignment_;
      view->metadata_ = std::move(current->metadata_);
      view->tensors_ = std::move(current->tensors_);
      view->tensor_index_ = std::move(current->tensor_index_);
      view->size_ = current->size_;
      view->mapped_regions_ = std::move(current->mapped_regions_);
      view->mapped_regions_.reserve(view->mapped_regions_.size() +
                                    pieces.size());
      view->shards_.reserve(1 + pieces.size());
      view->shards_.push_back(std::move(current));
      current = std::move(view);
      combined = true;
    }
    current->size_ += overlay->size_;
    current->mapped_regions_.push_back(
        {overlay->data_, overlay->size_, overlay->fd_});
    for (const auto& [index, tensor] : swaps) {
      current->tensors_[index] = *tensor;
    }
    for (const auto* tensor : adds) {
      current->tensor_index_.emplace(tensor->name, current->tensors_.size());
      current->tensors_.push_back(*tensor);
    }
    std::fprintf(stderr, "tensor overlay: %zu tensors from %s\n",
                 swaps.size() + adds.size(), piece.c_str());
    current->shards_.push_back(std::move(overlay));
  }
  return current;
}

std::unique_ptr<GgufReader> GgufReader::OpenSingleFile(
    const std::filesystem::path& path, std::string* error_msg) {
  const int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    if (error_msg != nullptr) {
      *error_msg = "Failed to open file: " + path.string();
    }
    return nullptr;
  }

  struct stat sb{};
  if (fstat(fd, &sb) != 0 || sb.st_size <= 0) {
    close(fd);
    if (error_msg != nullptr) {
      *error_msg = "Invalid or empty file: " + path.string();
    }
    return nullptr;
  }

  const auto size = static_cast<std::size_t>(sb.st_size);
  void* const addr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (addr == MAP_FAILED) {
    close(fd);
    if (error_msg != nullptr) {
      *error_msg = "Failed to mmap file: " + path.string();
    }
    return nullptr;
  }
  (void)madvise(addr, size, MADV_SEQUENTIAL);

  auto reader = std::unique_ptr<GgufReader>(new GgufReader());
  reader->mmap_addr_ = addr;
  reader->data_ = static_cast<const std::uint8_t*>(addr);
  reader->size_ = size;
  reader->fd_ = fd;
  reader->owns_mmap_ = true;

  try {
    if (!reader->ParseHeaders(error_msg)) {
      if (error_msg && error_msg->empty())
        *error_msg = "Malformed or truncated GGUF";
      return nullptr;
    }
  } catch (const std::bad_alloc&) {
    if (error_msg)
      *error_msg = "Insufficient memory for GGUF descriptors";
    return nullptr;
  }
  reader->mapped_regions_.push_back(
      {reader->data_, reader->size_, reader->fd_});
  return reader;
}

std::unique_ptr<GgufReader> GgufReader::OpenSplitFileSet(
    const std::filesystem::path& path, std::unique_ptr<GgufReader> first,
    std::string* error_msg, std::span<const std::filesystem::path> declared) {
  const auto split_count = first->GetMetadataUint32("split.count").value_or(1U);
  const auto split_no = first->GetMetadataUint32("split.no");
  if (!split_no.has_value() || *split_no >= split_count) {
    if (error_msg != nullptr) {
      *error_msg = "Invalid split GGUF metadata in " + path.string();
    }
    return nullptr;
  }

  const std::string filename = path.filename().string();
  const std::regex split_pattern{R"(^(.*)-([0-9]+)-of-([0-9]+)\.gguf$)"};
  std::smatch match;
  if (declared.empty() && !std::regex_match(filename, match, split_pattern)) {
    if (error_msg != nullptr) {
      *error_msg =
          "Split GGUF filename does not match "
          "<name>-00001-of-00002.gguf: " +
          filename;
    }
    return nullptr;
  }

  const std::string prefix = declared.empty() ? match[1].str() : "";
  const std::size_t index_width = declared.empty() ? match[2].str().size() : 0;
  const std::size_t count_width = declared.empty() ? match[3].str().size() : 0;
  const auto build_path = [&](std::uint32_t index) {
    // A manifest's ordered file set is authoritative. Never discover extra
    // sibling paths outside it, even for conventional split filenames.
    if (!declared.empty())
      return declared[index];
    std::ostringstream name;
    name << prefix << '-' << std::setfill('0')
         << std::setw(static_cast<int>(index_width)) << (index + 1) << "-of-"
         << std::setw(static_cast<int>(count_width)) << split_count << ".gguf";
    return path.parent_path() / name.str();
  };

  std::vector<std::unique_ptr<GgufReader>> shards(split_count);
  shards[*split_no] = std::move(first);
  for (std::uint32_t i = 0; i < split_count; ++i) {
    if (shards[i]) {
      continue;
    }
    const auto shard_path = build_path(i);
    shards[i] = OpenSingleFile(shard_path, error_msg);
    if (!shards[i]) {
      if (error_msg != nullptr && error_msg->empty()) {
        *error_msg = "Failed to open split GGUF shard: " + shard_path.string();
      }
      return nullptr;
    }
  }

  const auto architecture =
      shards[0]->GetMetadataString("general.architecture");
  // Validate every declared total, regardless of the entry shard.
  std::optional<std::uint64_t> total_tensor_count;
  for (std::uint32_t i = 0; i < split_count; ++i) {
    if (shards[i]->FindMetadata("split.tensors.count")) {
      const auto total = shards[i]->GetMetadataUint64("split.tensors.count");
      if (!total || (total_tensor_count && total != total_tensor_count)) {
        if (error_msg)
          *error_msg = "Invalid or inconsistent split.tensors.count in " +
                       build_path(i).string();
        return nullptr;
      }
      total_tensor_count = total;
    }
    const auto shard_no = shards[i]->GetMetadataUint32("split.no");
    const auto shard_count = shards[i]->GetMetadataUint32("split.count");
    const auto shard_architecture =
        shards[i]->GetMetadataString("general.architecture");
    if (!shard_no.has_value() || *shard_no != i || !shard_count.has_value() ||
        *shard_count != split_count ||
        shards[i]->GetVersion() != shards[0]->GetVersion() ||
        (shard_architecture.has_value() &&
         shard_architecture != architecture)) {
      if (error_msg != nullptr) {
        *error_msg =
            "Inconsistent split GGUF shard metadata: " + build_path(i).string();
      }
      return nullptr;
    }
  }

  if (!total_tensor_count) {
    if (error_msg)
      *error_msg = "Missing split.tensors.count in GGUF shard set";
    return nullptr;
  }

  auto combined = std::unique_ptr<GgufReader>(new GgufReader());
  combined->version_ = shards[0]->version_;
  combined->alignment_ = shards[0]->alignment_;
  combined->metadata_ = shards[0]->metadata_;
  std::size_t actual_count = 0;
  for (const auto& shard : shards) {
    if (shard->tensors_.size() >
            std::numeric_limits<std::size_t>::max() - actual_count ||
        shard->size_ >
            std::numeric_limits<std::size_t>::max() - combined->size_)
      return nullptr;
    actual_count += shard->tensors_.size();
    combined->size_ += shard->size_;
  }
  if (actual_count != *total_tensor_count) {
    if (error_msg)
      *error_msg = "Split GGUF tensor count mismatch";
    return nullptr;
  }
  combined->tensors_.reserve(actual_count);
  combined->tensor_index_.reserve(
      static_cast<std::size_t>(*total_tensor_count));
  combined->mapped_regions_.reserve(split_count);

  for (const auto& shard : shards) {
    combined->mapped_regions_.push_back(
        {shard->data_, shard->size_, shard->fd_});
    for (const auto& tensor : shard->tensors_) {
      if (combined->tensor_index_.contains(tensor.name)) {
        if (error_msg != nullptr) {
          *error_msg = "Duplicate tensor across split GGUF shards: " +
                       std::string(tensor.name);
        }
        return nullptr;
      }
      combined->tensor_index_[tensor.name] = combined->tensors_.size();
      combined->tensors_.push_back(tensor);
    }
  }

  if (combined->tensors_.size() != *total_tensor_count) {
    if (error_msg != nullptr) {
      *error_msg = "Split GGUF tensor count mismatch: expected " +
                   std::to_string(*total_tensor_count) + ", found " +
                   std::to_string(combined->tensors_.size());
    }
    return nullptr;
  }

  combined->shards_ = std::move(shards);
  return combined;
}

std::unique_ptr<GgufReader> GgufReader::OpenMemory(const void* data,
                                                   std::size_t size,
                                                   std::string* error_msg) {
  if (data == nullptr || size < 24) {
    if (error_msg != nullptr) {
      *error_msg = "Invalid memory buffer for GGUF";
    }
    return nullptr;
  }

  auto reader = std::unique_ptr<GgufReader>(new GgufReader());
  reader->mmap_addr_ = nullptr;
  reader->data_ = static_cast<const std::uint8_t*>(data);
  reader->size_ = size;
  reader->fd_ = -1;
  reader->owns_mmap_ = false;

  try {
    if (!reader->ParseHeaders(error_msg)) {
      if (error_msg && error_msg->empty())
        *error_msg = "Malformed or truncated GGUF";
      return nullptr;
    }
  } catch (const std::bad_alloc&) {
    if (error_msg)
      *error_msg = "Insufficient memory for GGUF descriptors";
    return nullptr;
  }
  reader->mapped_regions_.push_back(
      {reader->data_, reader->size_, reader->fd_});
  return reader;
}

bool GgufReader::ParseHeaders(std::string* error_msg) {
  if (size_ < 24) {
    if (error_msg != nullptr) {
      *error_msg = "File too small for GGUF header";
    }
    return false;
  }

  if (std::memcmp(data_, kGgufMagic.data(), 4) != 0) {
    if (error_msg != nullptr) {
      *error_msg = "Invalid GGUF magic header";
    }
    return false;
  }

  std::size_t offset = 4;
  if (!ReadPod(data_, size_, offset, version_)) {
    if (error_msg != nullptr) {
      *error_msg = "Failed to read GGUF version";
    }
    return false;
  }

  if (version_ != 2 && version_ != 3) {
    if (error_msg != nullptr) {
      *error_msg = "Unsupported GGUF version: " + std::to_string(version_);
    }
    return false;
  }

  std::uint64_t tensor_count = 0;
  std::uint64_t metadata_count = 0;
  if (!ReadPod(data_, size_, offset, tensor_count) ||
      !ReadPod(data_, size_, offset, metadata_count)) {
    if (error_msg != nullptr) {
      *error_msg = "Failed to read tensor/metadata counts";
    }
    return false;
  }

  // Bound host-side descriptor allocations independently of mapped weight size.
  std::size_t budget = 128 * 1024 * 1024;
  const auto charge = [&](std::uint64_t count, std::size_t item_bytes) {
    if (count > budget / item_bytes)
      return false;
    budget -= static_cast<std::size_t>(count) * item_bytes;
    return true;
  };
  if (metadata_count > (size_ - offset) / 13 ||
      tensor_count > (size_ - offset) / 32 ||
      !charge(metadata_count, sizeof(GgufMetadataValue) + 64) ||
      !charge(tensor_count, sizeof(GgufTensorInfo) + 128)) {
    if (error_msg)
      *error_msg = "GGUF descriptor counts exceed file or memory limits";
    return false;
  }
  metadata_.reserve(metadata_count);

  // Parse metadata key-value pairs
  for (std::uint64_t i = 0; i < metadata_count; ++i) {
    std::string_view key;
    if (!ReadString(data_, size_, offset, key)) {
      if (error_msg != nullptr) {
        *error_msg = "Failed to read metadata key";
      }
      return false;
    }

    if (key.empty() || key.size() > 65535 || !charge(key.size(), 1)) {
      if (error_msg)
        *error_msg = "GGUF metadata key exceeds limits";
      return false;
    }
    std::uint32_t val_type_raw = 0;
    if (!ReadPod(data_, size_, offset, val_type_raw)) {
      if (error_msg != nullptr) {
        *error_msg = "Failed to read metadata type for key " + std::string(key);
      }
      return false;
    }

    if (val_type_raw > static_cast<std::uint32_t>(GgufValueType::kFloat64))
      return false;
    const auto val_type = static_cast<GgufValueType>(val_type_raw);
    GgufMetadataValue meta_val;
    meta_val.type = val_type;

    switch (val_type) {
      case GgufValueType::kUint8: {
        std::uint8_t v = 0;
        if (!ReadPod(data_, size_, offset, v)) {
          return false;
        }
        meta_val.value = static_cast<std::uint64_t>(v);
        break;
      }
      case GgufValueType::kInt8: {
        std::int8_t v = 0;
        if (!ReadPod(data_, size_, offset, v)) {
          return false;
        }
        meta_val.value = static_cast<std::int64_t>(v);
        break;
      }
      case GgufValueType::kUint16: {
        std::uint16_t v = 0;
        if (!ReadPod(data_, size_, offset, v)) {
          return false;
        }
        meta_val.value = static_cast<std::uint64_t>(v);
        break;
      }
      case GgufValueType::kInt16: {
        std::int16_t v = 0;
        if (!ReadPod(data_, size_, offset, v)) {
          return false;
        }
        meta_val.value = static_cast<std::int64_t>(v);
        break;
      }
      case GgufValueType::kUint32: {
        std::uint32_t v = 0;
        if (!ReadPod(data_, size_, offset, v)) {
          return false;
        }
        meta_val.value = static_cast<std::uint64_t>(v);
        break;
      }
      case GgufValueType::kInt32: {
        std::int32_t v = 0;
        if (!ReadPod(data_, size_, offset, v)) {
          return false;
        }
        meta_val.value = static_cast<std::int64_t>(v);
        break;
      }
      case GgufValueType::kFloat32: {
        float v = 0.0F;
        if (!ReadPod(data_, size_, offset, v)) {
          return false;
        }
        meta_val.value = static_cast<double>(v);
        break;
      }
      case GgufValueType::kBool: {
        std::uint8_t v = 0;
        if (!ReadPod(data_, size_, offset, v) || v > 1) {
          return false;
        }
        meta_val.value = (v != 0);
        break;
      }
      case GgufValueType::kString: {
        std::string_view s;
        if (!ReadString(data_, size_, offset, s)) {
          return false;
        }
        if (!charge(s.size(), 1))
          return false;
        meta_val.value = s;
        break;
      }
      case GgufValueType::kUint64: {
        std::uint64_t v = 0;
        if (!ReadPod(data_, size_, offset, v)) {
          return false;
        }
        meta_val.value = v;
        break;
      }
      case GgufValueType::kInt64: {
        std::int64_t v = 0;
        if (!ReadPod(data_, size_, offset, v)) {
          return false;
        }
        meta_val.value = v;
        break;
      }
      case GgufValueType::kFloat64: {
        double v = 0.0;
        if (!ReadPod(data_, size_, offset, v)) {
          return false;
        }
        meta_val.value = v;
        break;
      }
      case GgufValueType::kArray: {
        std::uint32_t item_type_raw = 0;
        std::uint64_t array_len = 0;
        if (!ReadPod(data_, size_, offset, item_type_raw) ||
            !ReadPod(data_, size_, offset, array_len)) {
          return false;
        }
        if (item_type_raw >
                static_cast<std::uint32_t>(GgufValueType::kFloat64) ||
            item_type_raw == static_cast<std::uint32_t>(GgufValueType::kArray))
          return false;
        constexpr std::size_t item_bytes[] = {1, 1, 2, 2, 4, 4, 4,
                                              1, 8, 0, 8, 8, 8};
        if (offset > size_ ||
            array_len > (size_ - offset) / item_bytes[item_type_raw] ||
            !charge(array_len,
                    item_type_raw == 8 ? sizeof(std::string_view) : 8))
          return false;
        const auto item_type = static_cast<GgufValueType>(item_type_raw);
        if (item_type == GgufValueType::kString) {
          std::vector<std::string_view> str_arr;
          str_arr.reserve(array_len);
          for (std::uint64_t a = 0; a < array_len; ++a) {
            std::string_view s;
            if (!ReadString(data_, size_, offset, s)) {
              return false;
            }
            if (!charge(s.size(), 1))
              return false;
            str_arr.push_back(s);
          }
          meta_val.value = std::move(str_arr);
        } else if (item_type == GgufValueType::kFloat32 ||
                   item_type == GgufValueType::kFloat64) {
          const auto bytes = item_type == GgufValueType::kFloat32 ? 4U : 8U;
          if (offset > size_ || array_len > (size_ - offset) / bytes)
            return false;
          std::vector<double> values;
          values.reserve(array_len);
          for (std::uint64_t a = 0; a < array_len; ++a) {
            double value = 0;
            if (item_type == GgufValueType::kFloat32) {
              float scalar = 0;
              if (!ReadPod(data_, size_, offset, scalar))
                return false;
              value = scalar;
            } else if (!ReadPod(data_, size_, offset, value)) {
              return false;
            }
            values.push_back(value);
          }
          meta_val.value = std::move(values);
        } else if (item_type == GgufValueType::kUint8 ||
                   item_type == GgufValueType::kUint16 ||
                   item_type == GgufValueType::kUint32 ||
                   item_type == GgufValueType::kBool ||
                   item_type == GgufValueType::kUint64) {
          // Writers pick the narrowest integer type; widen every width.
          std::vector<std::uint64_t> u_arr;
          u_arr.reserve(array_len);
          for (std::uint64_t a = 0; a < array_len; ++a) {
            std::uint64_t val = 0;
            if (item_type == GgufValueType::kUint8) {
              std::uint8_t val8 = 0;
              if (!ReadPod(data_, size_, offset, val8))
                return false;
              val = val8;
            } else if (item_type == GgufValueType::kUint16) {
              std::uint16_t val16 = 0;
              if (!ReadPod(data_, size_, offset, val16))
                return false;
              val = val16;
            } else if (item_type == GgufValueType::kUint32) {
              std::uint32_t val32 = 0;
              if (!ReadPod(data_, size_, offset, val32)) {
                return false;
              }
              val = val32;
            } else if (item_type == GgufValueType::kBool) {
              std::uint8_t boolean = 0;
              if (!ReadPod(data_, size_, offset, boolean) || boolean > 1)
                return false;
              val = boolean;
            } else {
              if (!ReadPod(data_, size_, offset, val)) {
                return false;
              }
            }
            u_arr.push_back(val);
          }
          meta_val.value = std::move(u_arr);
        } else if (item_type == GgufValueType::kInt8 ||
                   item_type == GgufValueType::kInt16 ||
                   item_type == GgufValueType::kInt32 ||
                   item_type == GgufValueType::kInt64) {
          std::vector<std::int64_t> i_arr;
          i_arr.reserve(array_len);
          for (std::uint64_t a = 0; a < array_len; ++a) {
            std::int64_t val = 0;
            if (item_type == GgufValueType::kInt8) {
              std::int8_t val8 = 0;
              if (!ReadPod(data_, size_, offset, val8))
                return false;
              val = val8;
            } else if (item_type == GgufValueType::kInt16) {
              std::int16_t val16 = 0;
              if (!ReadPod(data_, size_, offset, val16))
                return false;
              val = val16;
            } else if (item_type == GgufValueType::kInt32) {
              std::int32_t val32 = 0;
              if (!ReadPod(data_, size_, offset, val32)) {
                return false;
              }
              val = val32;
            } else if (!ReadPod(data_, size_, offset, val)) {
              return false;
            }
            i_arr.push_back(val);
          }
          meta_val.value = std::move(i_arr);
        } else {
          // Every scalar item type is decoded above; never store an array
          // entry without its values.
          return false;
        }
        break;
      }
    }

    if (key == "general.alignment") {
      const auto* value = std::get_if<std::uint64_t>(&meta_val.value);
      if (!value || !std::has_single_bit(*value) || *value > UINT32_MAX) {
        if (error_msg)
          *error_msg = "Invalid GGUF alignment";
        return false;
      }
      alignment_ = *value;
    }
    if (!metadata_.emplace(key, std::move(meta_val)).second) {
      if (error_msg)
        *error_msg = "Duplicate GGUF metadata key";
      return false;
    }
  }

  // Parse tensor infos
  tensors_.reserve(tensor_count);
  tensor_index_.reserve(tensor_count);

  for (std::uint64_t i = 0; i < tensor_count; ++i) {
    GgufTensorInfo info;
    if (!ReadString(data_, size_, offset, info.name)) {
      if (error_msg != nullptr) {
        *error_msg = "Failed to read tensor name";
      }
      return false;
    }

    if (info.name.empty() || info.name.size() > 65535 ||
        !charge(info.name.size(), 1))
      return false;
    std::uint32_t n_dims = 0;
    if (!ReadPod(data_, size_, offset, n_dims) || n_dims == 0 || n_dims > 8) {
      if (error_msg != nullptr) {
        *error_msg = "Invalid tensor dimensions count";
      }
      return false;
    }

    info.dimensions.resize(n_dims);
    for (std::uint32_t d = 0; d < n_dims; ++d) {
      if (!ReadPod(data_, size_, offset, info.dimensions[d])) {
        return false;
      }
    }

    std::uint32_t type_raw = 0;
    if (!ReadPod(data_, size_, offset, type_raw)) {
      return false;
    }
    if (type_raw > UINT16_MAX)
      return false;
    info.type = static_cast<GgmlType>(type_raw);
    const auto elements = info.ElementCount();
    const auto block = quant::QuantizedBlockElements(info.type);
    info.size_bytes = quant::EncodedSizeBytes(info.type, elements);
    if (!info.size_bytes || (block && info.dimensions.front() % block != 0)) {
      if (error_msg) {
        // Name the cause: a storage type this build has no reader for is
        // reported by its GGML number, a known type with a bad shape by name.
        const std::string_view type_name = ToString(info.type);
        if (type_name == "UNKNOWN" && elements != 0) {
          *error_msg = "Unsupported GGUF storage type " +
                       std::to_string(type_raw) + " in tensor " +
                       std::string(info.name);
        } else {
          *error_msg =
              "Invalid GGUF tensor shape or unsupported storage type: " +
              std::string(info.name) + " (" + std::string(type_name) + ")";
        }
      }
      return false;
    }

    if (!ReadPod(data_, size_, offset, info.offset)) {
      return false;
    }

    if (!tensor_index_.emplace(info.name, tensors_.size()).second) {
      if (error_msg)
        *error_msg = "Duplicate GGUF tensor name";
      return false;
    }
    tensors_.push_back(std::move(info));
  }

  // Align data payload base to alignment boundary
  const auto padding = (alignment_ - offset % alignment_) % alignment_;
  if (offset > size_ || padding > size_ - offset)
    return false;
  const std::size_t data_base = offset + padding;
  for (auto& tensor : tensors_) {
    if (tensor.offset % alignment_ != 0 || tensor.offset > size_ - data_base ||
        tensor.size_bytes > size_ - data_base - tensor.offset) {
      if (error_msg != nullptr) {
        *error_msg = "Tensor extent or alignment is invalid: " +
                     std::string(tensor.name);
      }
      return false;
    }
    tensor.data = data_ + data_base + tensor.offset;
  }

  return true;
}

const GgufMetadataValue* GgufReader::FindMetadata(
    std::string_view key) const noexcept {
  auto it = metadata_.find(key);
  if (it != metadata_.end()) {
    return &it->second;
  }
  return nullptr;
}

std::optional<std::string_view> GgufReader::GetMetadataString(
    std::string_view key) const noexcept {
  const auto* meta = FindMetadata(key);
  if (meta != nullptr &&
      std::holds_alternative<std::string_view>(meta->value)) {
    return std::get<std::string_view>(meta->value);
  }
  return std::nullopt;
}

std::optional<std::uint32_t> GgufReader::GetMetadataUint32(
    std::string_view key) const noexcept {
  const auto* meta = FindMetadata(key);
  if (meta == nullptr) {
    return std::nullopt;
  }
  if (const auto* value = std::get_if<std::uint64_t>(&meta->value)) {
    if (std::in_range<std::uint32_t>(*value)) {
      return static_cast<std::uint32_t>(*value);
    }
  } else if (const auto* value = std::get_if<std::int64_t>(&meta->value)) {
    if (std::in_range<std::uint32_t>(*value)) {
      return static_cast<std::uint32_t>(*value);
    }
  }
  return std::nullopt;
}

std::optional<std::uint64_t> GgufReader::GetMetadataUint64(
    std::string_view key) const noexcept {
  const auto* meta = FindMetadata(key);
  if (meta == nullptr) {
    return std::nullopt;
  }
  if (const auto* value = std::get_if<std::uint64_t>(&meta->value)) {
    return *value;
  }
  if (const auto* value = std::get_if<std::int64_t>(&meta->value)) {
    if (std::in_range<std::uint64_t>(*value)) {
      return static_cast<std::uint64_t>(*value);
    }
  }
  return std::nullopt;
}

std::optional<float> GgufReader::GetMetadataFloat32(
    std::string_view key) const noexcept {
  const auto* meta = FindMetadata(key);
  if (meta == nullptr) {
    return std::nullopt;
  }
  if (const auto* value = std::get_if<double>(&meta->value)) {
    return static_cast<float>(*value);
  }
  // Whole-number floats are sometimes written as an integer KV: inkling2_loop
  // stores attention.log_scale_floor = 8192 as UINT32. Accept an integer a
  // float represents exactly, refuse anything that would round.
  constexpr std::int64_t kExactFloatLimit = 1 << 24;
  if (const auto* value = std::get_if<std::uint64_t>(&meta->value)) {
    if (std::in_range<std::int64_t>(*value) &&
        static_cast<std::int64_t>(*value) <= kExactFloatLimit) {
      return static_cast<float>(*value);
    }
  } else if (const auto* value = std::get_if<std::int64_t>(&meta->value)) {
    if (*value >= -kExactFloatLimit && *value <= kExactFloatLimit) {
      return static_cast<float>(*value);
    }
  }
  return std::nullopt;
}

std::optional<bool> GgufReader::GetMetadataBool(
    std::string_view key) const noexcept {
  const auto* meta = FindMetadata(key);
  if (meta != nullptr && std::holds_alternative<bool>(meta->value)) {
    return std::get<bool>(meta->value);
  }
  return std::nullopt;
}

std::vector<std::string_view> GgufReader::GetMetadataStringArray(
    std::string_view key) const {
  const auto* meta = FindMetadata(key);
  if (meta != nullptr &&
      std::holds_alternative<std::vector<std::string_view>>(meta->value)) {
    return std::get<std::vector<std::string_view>>(meta->value);
  }
  return {};
}

std::vector<std::uint64_t> GgufReader::GetMetadataUintArray(
    std::string_view key) const {
  const auto* meta = FindMetadata(key);
  if (meta == nullptr) {
    return {};
  }
  if (const auto* values =
          std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
    return *values;
  }
  if (const auto* values =
          std::get_if<std::vector<std::int64_t>>(&meta->value)) {
    std::vector<std::uint64_t> out;
    out.reserve(values->size());
    for (const std::int64_t value : *values) {
      if (value < 0) {
        return {};
      }
      out.push_back(static_cast<std::uint64_t>(value));
    }
    return out;
  }
  return {};
}

std::vector<std::uint64_t> GgufReader::SlidingWindowPattern(
    std::string_view key, std::uint32_t layers) const {
  // Check the model limit before expanding a scalar period to block_count.
  if (layers > std::tuple_size_v<decltype(ModelConfig::use_rope)>) {
    return {};
  }
  std::vector<std::uint64_t> pattern = GetMetadataUintArray(key);
  const auto period = GetMetadataUint32(key);
  if (pattern.empty() && period.has_value() && *period > 0U) {
    pattern.reserve(layers);
    for (std::uint32_t i = 0; i < layers; ++i) {
      pattern.push_back(i % *period < *period - 1U ? 1U : 0U);
    }
  }
  return pattern;
}

const GgufTensorInfo* GgufReader::FindTensor(
    std::string_view name) const noexcept {
  auto it = tensor_index_.find(name);
  if (it != tensor_index_.end()) {
    return &tensors_[it->second];
  }
  return nullptr;
}

bool GgufReader::HasTensor(std::string_view name) const noexcept {
  return tensor_index_.contains(name);
}

std::string GgufReader::GetQuantizationLabel() const {
  // `general.file_type` is deliberately not consulted. The Unsloth UD-*_K_XL
  // artifacts this repo targets carry a stale one -- UD-Q8_K_XL records ftype
  // 15 (Q4_K_M), which is what llama-bench prints for it -- so the recorded
  // value is not evidence about the weights. The tensor table always is.
  //
  // Weighted by element count, not by tensor count: an artifact carries
  // hundreds of tiny F32 norms that would otherwise outvote every projection.
  // Element count also avoids needing each format's byte geometry here, which
  // lives in quant::QuantizedRowBytes and would invert this file's dependency
  // direction.
  std::unordered_map<std::uint16_t, std::uint64_t> elements_by_type;
  std::uint64_t total_elements = 0;
  for (const auto& tensor : tensors_) {
    const std::uint64_t count = tensor.ElementCount();
    elements_by_type[static_cast<std::uint16_t>(tensor.type)] += count;
    total_elements += count;
  }
  if (elements_by_type.empty() || total_elements == 0) {
    return "unknown";
  }
  const auto dominant = std::ranges::max_element(
      elements_by_type, {}, [](const auto& entry) { return entry.second; });
  std::string label(ToString(static_cast<GgmlType>(dominant->first)));
  // The UD-*_K_XL targets spread seven formats across the projections, so
  // naming only the largest would read as a claim about the whole file. Four
  // fifths is the line between "this artifact is that format" and "this is a
  // mix".
  if (dominant->second * 5 < total_elements * 4) {
    label += " mixed";
  }
  return label;
}

bool GgufReader::HasMtpTensors() const noexcept {
  return std::ranges::any_of(tensors_, [](const auto& t) {
    return t.name.starts_with("mtp.") ||
           t.name.find(".mtp.") != std::string_view::npos ||
           t.name.find(".nextn.") != std::string_view::npos;
  });
}

bool GgufReader::HasVisionTensors() const noexcept {
  return std::ranges::any_of(tensors_, [](const auto& t) {
    return t.name.starts_with("model.visual") ||
           t.name.starts_with("visual.") || t.name.starts_with("v.");
  });
}

std::optional<ModelConfig> GgufReader::ExtractModelConfig(
    std::string* error_msg) const {
  ModelConfig config;

  // 1. Check architecture prefix (e.g. "qwen2", "qwen3", "qwen35", "llama")
  auto arch_str = GetMetadataString("general.architecture").value_or("qwen");
  config.architecture = std::string(arch_str);
  const std::string prefix = config.architecture + ".";

  // 2. Read standard architectural hyperparameters
  const auto total_layers =
      GetMetadataUint32(prefix + "block_count").value_or(config.num_layers);
  if (auto val = GetMetadataUint32(prefix + "embedding_length")) {
    config.hidden_size = *val;
  }
  if (auto val = GetMetadataUint32(prefix + "feed_forward_length")) {
    config.intermediate_size = *val;
  }
  // KAT: qwen35moe expert metadata. Dense qwen35 leaves these at 0.
  if (auto val = GetMetadataUint32(prefix + "expert_count")) {
    config.expert_count = *val;
  }
  if (auto val = GetMetadataUint32(prefix + "expert_used_count")) {
    config.expert_used_count = *val;
    config.expert_used_file = *val;
    if (const char* env = ::superroc::core::GetEnv("SUPERROC_ROUTED_EXPERTS");
        env != nullptr) {
      const int routed = std::atoi(env);
      if (routed > 0 && static_cast<std::uint32_t>(routed) < *val)
        config.expert_used_count = static_cast<std::uint32_t>(routed);
    }
  }
  if (auto val = GetMetadataUint32(prefix + "expert_feed_forward_length")) {
    config.expert_feed_forward_length = *val;
  }
  if (auto val =
          GetMetadataUint32(prefix + "expert_shared_feed_forward_length")) {
    config.expert_shared_feed_forward_length = *val;
  }
  config.is_moe = config.expert_count > 0;
  if (auto val = GetMetadataUint32(prefix + "attention.head_count")) {
    config.num_attention_heads = *val;
  }
  if (auto val = GetMetadataUint32(prefix + "attention.head_count_kv")) {
    config.num_key_value_heads = *val;
  }
  if (auto val = GetMetadataUint32(prefix + "attention.key_length")) {
    config.head_dim = *val;
  } else if (config.num_attention_heads > 0) {
    config.head_dim = config.hidden_size / config.num_attention_heads;
  }
  if (auto val = GetMetadataUint32(prefix + "context_length")) {
    config.context_length = *val;
  }
  if (auto val = GetMetadataUint32(prefix + "full_attention_interval")) {
    config.full_attention_interval = *val;
  }
  if (auto val = GetMetadataUint32(prefix + "ssm.conv_kernel")) {
    config.ssm_conv_kernel = *val;
  }
  if (auto val = GetMetadataUint32(prefix + "ssm.state_size")) {
    config.ssm_state_size = *val;
  }
  if (auto val = GetMetadataUint32(prefix + "ssm.group_count")) {
    config.ssm_group_count = *val;
  }
  if (auto val = GetMetadataUint32(prefix + "ssm.time_step_rank")) {
    config.ssm_time_step_rank = *val;
  }
  if (auto val = GetMetadataUint32(prefix + "ssm.inner_size")) {
    config.ssm_inner_size = *val;
  }
  if (auto val = GetMetadataFloat32(prefix + "rope.freq_base")) {
    config.rope_theta = *val;
  }
  if (auto val = GetMetadataUint32(prefix + "rope.dimension_count")) {
    config.rotary_dim = *val;
  } else {
    config.rotary_dim = config.head_dim;
  }

  // 3. MTP speculative layers are included in qwen35.block_count but are not
  // part of the main autoregressive transformer stack.
  const auto embedded_mtp_layers =
      GetMetadataUint32(prefix + "nextn_predict_layers");
  config.mtp_num_layers =
      embedded_mtp_layers.value_or(HasMtpTensors() ? 1U : 0U);
  const std::uint32_t layers_in_block_count = embedded_mtp_layers.value_or(0U);
  if (layers_in_block_count > total_layers) {
    if (error_msg != nullptr) {
      *error_msg = "MTP layer count exceeds qwen block count";
    }
    return std::nullopt;
  }
  config.num_layers = total_layers - layers_in_block_count;

  // 4. Assert text-only contract
  if (HasVisionTensors()) {
    config.is_text_only = false;
    if (error_msg != nullptr) {
      *error_msg =
          "Model contains vision encoder tensors; text-only contract violation";
    }
    return std::nullopt;
  }
  config.is_text_only = true;

  // 5. Model name
  if (auto name = GetMetadataString("general.name")) {
    config.model_name = std::string(*name);
  }
  if (const auto* token_embd = FindTensor("token_embd.weight");
      token_embd != nullptr && config.hidden_size > 0) {
    const auto elements = token_embd->ElementCount();
    if ((elements % config.hidden_size) == 0) {
      config.vocab_size =
          static_cast<std::uint32_t>(elements / config.hidden_size);
    }
  }

  // GLIMMER: muse-glimmer is an attention-only chassis on the qwen config.
  // Interval 1 makes FullAttentionLayerCount() == num_layers and the existing
  // decode index `l / interval` equal the layer index. SSM scalars stay at
  // their defaults so SsmValueSize() does not divide by zero; SsmLayerCount()
  // is 0 because every layer is attention.
  if (superroc::core::IsModelFamily(
          config.architecture, superroc::core::ModelFamilyId::kMuseGlimmer)) {
    if (HasMtpTensors() || embedded_mtp_layers.value_or(0U) != 0U) {
      if (error_msg != nullptr) {
        *error_msg = "muse-glimmer does not support MTP";
      }
      return std::nullopt;
    }
    config.num_layers = total_layers;
    config.mtp_num_layers = 0;
    config.attention_only = true;
    config.attn_gate_mode = AttnGateMode::kSeparate;
    config.rope_variant = RopeVariant::kNorm;
    config.full_attention_interval = 1;
    config.norm_eps_post = 1.0e-8F;

    const auto eps =
        GetMetadataFloat32(prefix + "attention.layer_norm_rms_epsilon");
    if (!eps.has_value() || !(*eps > 0.0F)) {
      if (error_msg != nullptr) {
        *error_msg = "muse-glimmer is missing attention.layer_norm_rms_epsilon";
      }
      return std::nullopt;
    }
    config.norm_eps_pre = *eps;

    const auto window = GetMetadataUint32(prefix + "attention.sliding_window");
    if (!window.has_value() || *window != 2048U) {
      if (error_msg != nullptr) {
        *error_msg = "muse-glimmer sliding_window must be 2048";
      }
      return std::nullopt;
    }
    config.swa_window = *window;

    const auto scale = GetMetadataFloat32(prefix + "logit_scale");
    if (!scale.has_value() || *scale == 0.0F) {
      if (error_msg != nullptr) {
        *error_msg = "muse-glimmer is missing logit_scale";
      }
      return std::nullopt;
    }
    config.logit_scale = *scale;

    const auto softcap = GetMetadataFloat32(prefix + "final_logit_softcapping");
    if (!softcap.has_value() || !(*softcap > 0.0F)) {
      if (error_msg != nullptr) {
        *error_msg = "muse-glimmer is missing final_logit_softcapping";
      }
      return std::nullopt;
    }
    config.final_softcap = *softcap;

    const auto pattern = SlidingWindowPattern(
        prefix + "attention.sliding_window_pattern", config.num_layers);
    if (pattern.size() != config.num_layers ||
        config.num_layers > config.use_rope.size()) {
      if (error_msg != nullptr) {
        *error_msg =
            "muse-glimmer sliding_window_pattern length must equal block_count";
      }
      return std::nullopt;
    }
    for (std::uint32_t i = 0; i < config.num_layers; ++i) {
      if (pattern[i] > 1U) {
        if (error_msg != nullptr) {
          *error_msg = "muse-glimmer sliding_window_pattern is not boolean";
        }
        return std::nullopt;
      }
      config.use_rope[i] = pattern[i] == 0U ? 0U : 1U;
    }
  }

  if (superroc::core::IsLfm2Family(config.architecture)) {
    if (HasMtpTensors()) {
      if (error_msg != nullptr) {
        *error_msg = "lfm2moe does not support MTP";
      }
      return std::nullopt;
    }
    config.num_layers = total_layers;
    config.mtp_num_layers = 0;
    config.lfm2 = true;
    const bool lfm2_dense = superroc::core::IsModelFamily(
        config.architecture, superroc::core::ModelFamilyId::kLfm2);
    if (total_layers == 0 || total_layers > config.lfm2_attn.size()) {
      if (error_msg != nullptr) {
        *error_msg = "lfm2moe block_count out of range";
      }
      return std::nullopt;
    }
    const auto kv = GetMetadataUintArray(prefix + "attention.head_count_kv");
    if (kv.size() != total_layers) {
      if (error_msg != nullptr) {
        *error_msg =
            "lfm2moe attention.head_count_kv must be a per-layer array";
      }
      return std::nullopt;
    }
    std::uint64_t kv_first = 0;
    std::uint32_t attn_seen = 0;
    std::uint32_t conv_seen = 0;
    for (std::uint32_t i = 0; i < total_layers; ++i) {
      if (kv[i] != 0) {
        if (kv_first == 0) {
          kv_first = kv[i];
        } else if (kv[i] != kv_first) {
          if (error_msg != nullptr) {
            *error_msg = "lfm2moe head_count_kv is not uniform";
          }
          return std::nullopt;
        }
        config.lfm2_attn[i] = 1;
        config.lfm2_kind_index[i] = static_cast<std::uint8_t>(attn_seen);
        ++attn_seen;
      } else {
        config.lfm2_attn[i] = 0;
        config.lfm2_kind_index[i] = static_cast<std::uint8_t>(conv_seen);
        ++conv_seen;
      }
    }
    if (kv_first == 0) {
      if (error_msg != nullptr) {
        *error_msg = "lfm2moe has no attention layer";
      }
      return std::nullopt;
    }
    config.num_key_value_heads = static_cast<std::uint32_t>(kv_first);
    if (lfm2_dense) {
      // Super Roc: dense lfm2 — every layer is a SwiGLU FFN, no router.
      if (config.expert_count != 0) {
        if (error_msg != nullptr) {
          *error_msg = "lfm2 (dense) must not carry experts";
        }
        return std::nullopt;
      }
      config.dense_lead_layers = total_layers;
      config.moe_sigmoid_bias = false;
    } else {
      const auto dense_lead =
          GetMetadataUint32(prefix + "leading_dense_block_count");
      if (!dense_lead.has_value()) {
        if (error_msg != nullptr) {
          *error_msg = "lfm2moe is missing leading_dense_block_count";
        }
        return std::nullopt;
      }
      config.dense_lead_layers = *dense_lead;
      const auto gating = GetMetadataUint32(prefix + "expert_gating_func");
      if (!gating.has_value() || *gating != 2U) {
        if (error_msg != nullptr) {
          *error_msg = "lfm2moe expert_gating_func must be 2 (sigmoid)";
        }
        return std::nullopt;
      }
      config.moe_sigmoid_bias = true;
    }
    const auto l_cache = GetMetadataUint32(prefix + "shortconv.l_cache");
    if (!l_cache.has_value()) {
      if (error_msg != nullptr) {
        *error_msg = "lfm2moe is missing shortconv.l_cache";
      }
      return std::nullopt;
    }
    config.shortconv_l_cache = *l_cache;
    const auto eps =
        GetMetadataFloat32(prefix + "attention.layer_norm_rms_epsilon");
    if (!eps.has_value() || !std::isfinite(*eps) || !(*eps > 0.0F)) {
      if (error_msg != nullptr) {
        *error_msg = "lfm2moe is missing attention.layer_norm_rms_epsilon";
      }
      return std::nullopt;
    }
    config.norm_eps_pre = *eps;
    if (!std::isfinite(config.rope_theta) || !(config.rope_theta > 0.0F)) {
      if (error_msg != nullptr) {
        *error_msg = "lfm2moe rope.freq_base is invalid";
      }
      return std::nullopt;
    }
    config.full_attention_interval = 4;                     // LFM2 chassis
    config.ssm_conv_kernel = config.shortconv_l_cache - 1;  // LFM2 chassis
    config.ssm_group_count = 0;                             // LFM2 chassis
    config.ssm_state_size = 0;                              // LFM2 chassis
    config.ssm_inner_size = config.hidden_size;             // LFM2 chassis
    config.ssm_time_step_rank = 1;                          // LFM2 chassis
    config.rope_variant = RopeVariant::kNeox;               // LFM2 chassis
    config.norm_eps_post = config.norm_eps_pre;             // LFM2 chassis
  }

  if (superroc::core::IsModelFamily(config.architecture,
                                    superroc::core::ModelFamilyId::kFlint)) {
    if (HasMtpTensors() || embedded_mtp_layers.value_or(0U) != 0U) {
      if (error_msg != nullptr) {
        *error_msg = "flint does not support MTP";
      }
      return std::nullopt;
    }
    config.flint = true;
    config.attn_sinks = true;
    config.num_layers = total_layers;
    config.mtp_num_layers = 0;
    config.full_attention_interval = 1;
    config.rope_variant = RopeVariant::kNeox;
    config.moe_sigmoid_bias = true;

    const auto eps =
        GetMetadataFloat32(prefix + "attention.layer_norm_rms_epsilon");
    if (!eps.has_value() || !std::isfinite(*eps) || !(*eps > 0.0F)) {
      if (error_msg != nullptr) {
        *error_msg = "flint is missing attention.layer_norm_rms_epsilon";
      }
      return std::nullopt;
    }
    config.norm_eps_pre = *eps;
    config.norm_eps_post = *eps;

    const auto window = GetMetadataUint32(prefix + "attention.sliding_window");
    if (!window.has_value() || *window != 513U) {
      if (error_msg != nullptr) {
        *error_msg = "flint sliding_window must be 513";
      }
      return std::nullopt;
    }
    config.swa_window = *window;

    const auto dense_lead =
        GetMetadataUint32(prefix + "leading_dense_block_count");
    if (!dense_lead.has_value() || *dense_lead == 0U) {
      if (error_msg != nullptr) {
        *error_msg = "flint is missing leading_dense_block_count";
      }
      return std::nullopt;
    }
    config.dense_lead_layers = *dense_lead;

    const auto gating = GetMetadataUint32(prefix + "expert_gating_func");
    if (!gating.has_value() || *gating != 2U) {
      if (error_msg != nullptr) {
        *error_msg = "flint expert_gating_func must be 2 (sigmoid)";
      }
      return std::nullopt;
    }

    if (auto vocab = GetMetadataUint32(prefix + "vocab_size")) {
      config.vocab_size = *vocab;
    }

    const auto pattern = SlidingWindowPattern(
        prefix + "attention.sliding_window_pattern", config.num_layers);
    if (pattern.size() != config.num_layers ||
        config.num_layers > config.use_rope.size()) {
      if (error_msg != nullptr) {
        *error_msg =
            "flint sliding_window_pattern length must equal block_count";
      }
      return std::nullopt;
    }
    for (std::uint32_t i = 0; i < config.num_layers; ++i) {
      if (pattern[i] > 1U) {
        if (error_msg != nullptr) {
          *error_msg = "flint sliding_window_pattern is not boolean";
        }
        return std::nullopt;
      }
      config.use_rope[i] = pattern[i] == 0U ? 0U : 1U;
    }
  }

  if (superroc::core::IsModelFamily(
          config.architecture, superroc::core::ModelFamilyId::kMiniCpm5Moe)) {
    if (HasMtpTensors() || embedded_mtp_layers.value_or(0U) != 0U) {
      if (error_msg != nullptr) {
        *error_msg = "minicpm5_moe does not support MTP";
      }
      return std::nullopt;
    }
    config.flint = true;
    config.minicpm5 = true;
    config.attn_sinks = false;
    config.num_layers = total_layers;
    config.mtp_num_layers = 0;
    config.full_attention_interval = 1;
    config.rope_variant = RopeVariant::kNeox;
    config.moe_sigmoid_bias = true;
    config.attn_gate_mode = AttnGateMode::kSeparate;
    config.swa_window = 0;

    const auto eps =
        GetMetadataFloat32(prefix + "attention.layer_norm_rms_epsilon");
    if (!eps.has_value() || !std::isfinite(*eps) || !(*eps > 0.0F)) {
      if (error_msg != nullptr) {
        *error_msg = "minicpm5_moe is missing attention.layer_norm_rms_epsilon";
      }
      return std::nullopt;
    }
    config.norm_eps_pre = *eps;
    config.norm_eps_post = *eps;

    if (config.num_layers > config.use_rope.size()) {
      if (error_msg != nullptr) {
        *error_msg = "minicpm5_moe block_count exceeds use_rope capacity";
      }
      return std::nullopt;
    }
    for (std::uint32_t i = 0; i < config.num_layers; ++i) {
      config.use_rope[i] = 1U;
    }

    const auto dense_lead =
        GetMetadataUint32(prefix + "leading_dense_block_count");
    if (!dense_lead.has_value() || *dense_lead == 0U ||
        *dense_lead >= config.num_layers) {
      if (error_msg != nullptr) {
        *error_msg =
            "minicpm5_moe leading_dense_block_count must be in [1, "
            "block_count)";
      }
      return std::nullopt;
    }
    config.dense_lead_layers = *dense_lead;

    const auto gating = GetMetadataUint32(prefix + "expert_gating_func");
    if (!gating.has_value() || *gating != 2U) {
      if (error_msg != nullptr) {
        *error_msg = "minicpm5_moe expert_gating_func must be 2 (sigmoid)";
      }
      return std::nullopt;
    }

    const auto weights_norm = GetMetadataBool(prefix + "expert_weights_norm");
    if (!weights_norm.has_value() || !*weights_norm) {
      if (error_msg != nullptr) {
        *error_msg = "minicpm5_moe expert_weights_norm must be true";
      }
      return std::nullopt;
    }

    const auto weights_scale =
        GetMetadataFloat32(prefix + "expert_weights_scale");
    if (!weights_scale.has_value() || !std::isfinite(*weights_scale) ||
        !(*weights_scale > 0.0F)) {
      if (error_msg != nullptr) {
        *error_msg = "minicpm5_moe is missing expert_weights_scale";
      }
      return std::nullopt;
    }
    config.expert_weights_scale = *weights_scale;

    const auto rope_dim = GetMetadataUint32(prefix + "rope.dimension_count");
    if (!rope_dim.has_value() || *rope_dim != config.head_dim) {
      if (error_msg != nullptr) {
        *error_msg = "minicpm5_moe rope.dimension_count must equal head_dim";
      }
      return std::nullopt;
    }

    const auto shared_count = GetMetadataUint32(prefix + "expert_shared_count");
    if (!shared_count.has_value() || *shared_count != 1U) {
      if (error_msg != nullptr) {
        *error_msg = "minicpm5_moe expert_shared_count must be 1";
      }
      return std::nullopt;
    }
    config.expert_shared_feed_forward_length =
        config.expert_feed_forward_length;
  }

  if (superroc::core::IsModelFamily(
          config.architecture, superroc::core::ModelFamilyId::kCohere2Moe)) {
    const auto fail = [error_msg](std::string_view key) {
      if (error_msg != nullptr) {
        *error_msg =
            "cohere2moe is missing or has an invalid " + std::string(key);
      }
      return std::nullopt;
    };
    if (HasMtpTensors() || embedded_mtp_layers.value_or(0U) != 0U) {
      if (error_msg != nullptr) {
        *error_msg = "cohere2moe does not support MTP";
      }
      return std::nullopt;
    }
    const auto fai_file = GetMetadataUint32(prefix + "full_attention_interval");
    if (fai_file.has_value() && *fai_file != 1U) {
      return fail("full_attention_interval (must be 1 when present)");
    }
    const auto eos_file = GetMetadataUint32("tokenizer.ggml.eos_token_id");
    if (!eos_file.has_value() || *eos_file != 255001U) {
      return fail("tokenizer.ggml.eos_token_id (must be 255001)");
    }
    config.flint = true;
    config.cohere2moe = true;
    config.attn_sinks = false;
    config.num_layers = total_layers;
    config.mtp_num_layers = 0;
    config.full_attention_interval = 1;
    config.rope_variant = RopeVariant::kNorm;
    config.moe_sigmoid_bias = false;
    config.attn_gate_mode = AttnGateMode::kFused;

    if (config.num_layers != 49U) {
      return fail("block_count (must be 49)");
    }
    if (config.num_layers > config.use_rope.size() ||
        config.num_layers > config.swa_pattern.size()) {
      return fail("block_count (exceeds layer capacity)");
    }
    if (config.hidden_size != 2048U) {
      return fail("embedding_length (must be 2048)");
    }
    if (config.intermediate_size != 3072U) {
      return fail("feed_forward_length (must be 3072)");
    }
    if (config.num_attention_heads != 32U) {
      return fail("attention.head_count (must be 32)");
    }
    if (config.num_key_value_heads != 4U) {
      return fail("attention.head_count_kv (must be 4)");
    }
    if (config.head_dim != 128U) {
      return fail("attention.key_length (must be 128)");
    }
    const auto value_len = GetMetadataUint32(prefix + "attention.value_length");
    if (!value_len.has_value() || *value_len != 128U) {
      return fail("attention.value_length (must be 128)");
    }
    if (config.context_length != 500000U) {
      return fail("context_length (must be 500000)");
    }
    if (config.vocab_size != 262144U) {
      return fail("vocab_size (must be 262144)");
    }
    const auto vocab = GetMetadataUint32(prefix + "vocab_size");
    if (!vocab.has_value() || *vocab != 262144U) {
      return fail("vocab_size (must be 262144)");
    }

    const auto eps =
        GetMetadataFloat32(prefix + "attention.layer_norm_rms_epsilon");
    if (!eps.has_value() || !std::isfinite(*eps) ||
        std::fabs(*eps - 1.0e-6F) > 1.0e-9F) {
      return fail("attention.layer_norm_rms_epsilon (must be 1e-6)");
    }
    config.norm_eps_pre = *eps;
    config.norm_eps_post = *eps;

    if (!std::isfinite(config.rope_theta) || config.rope_theta != 50000.0F) {
      return fail("rope.freq_base (must be 50000)");
    }
    const auto rope_dim = GetMetadataUint32(prefix + "rope.dimension_count");
    if (!rope_dim.has_value() || *rope_dim != config.head_dim) {
      return fail("rope.dimension_count (must equal head_dim)");
    }
    const auto rope_scaling = GetMetadataString(prefix + "rope.scaling.type");
    if (rope_scaling.has_value() && *rope_scaling != "none") {
      return fail("rope.scaling.type (must be none)");
    }

    const auto window = GetMetadataUint32(prefix + "attention.sliding_window");
    if (!window.has_value() || *window != 4096U) {
      return fail("attention.sliding_window (must be 4096)");
    }
    config.swa_window = *window;

    const auto pattern =
        GetMetadataUintArray(prefix + "attention.sliding_window_pattern");
    if (pattern.size() != config.num_layers) {
      return fail("attention.sliding_window_pattern (length must be 49)");
    }
    std::uint32_t n_full = 0;
    for (std::uint32_t i = 0; i < config.num_layers; ++i) {
      if (pattern[i] > 1U) {
        return fail("attention.sliding_window_pattern (not boolean)");
      }
      const bool windowed = pattern[i] != 0U;
      const bool expect_windowed = (i % 4U) != 0U;
      if (windowed != expect_windowed) {
        return fail("attention.sliding_window_pattern (period 4)");
      }
      // The file's engine applies RoPE on the windowed layers and the
      // dense lead only; the other full layers are NoPE.
      config.use_rope[i] = (windowed || i == 0U) ? 1U : 0U;
      config.swa_pattern[i] = windowed ? 1U : 0U;
      if (!windowed) {
        ++n_full;
      }
    }
    if (n_full != 13U) {
      return fail("attention.sliding_window_pattern (13 full layers)");
    }

    const auto dense_lead =
        GetMetadataUint32(prefix + "leading_dense_block_count");
    if (!dense_lead.has_value() || *dense_lead != 1U) {
      return fail("leading_dense_block_count (must be 1)");
    }
    config.dense_lead_layers = *dense_lead;

    if (config.expert_count != 128U) {
      return fail("expert_count (must be 128)");
    }
    if (config.expert_used_count != 8U || config.ExpertsInFile() != 8U) {
      return fail("expert_used_count (must be 8)");
    }
    if (config.expert_feed_forward_length != 768U) {
      return fail("expert_feed_forward_length (must be 768)");
    }
    const auto gating = GetMetadataUint32(prefix + "expert_gating_func");
    if (!gating.has_value() || *gating != 2U) {
      return fail("expert_gating_func (must be 2, sigmoid)");
    }
    const auto weights_norm = GetMetadataBool(prefix + "expert_weights_norm");
    if (!weights_norm.has_value() || *weights_norm) {
      return fail("expert_weights_norm (must be false)");
    }
    const auto weights_scale =
        GetMetadataFloat32(prefix + "expert_weights_scale");
    if (weights_scale.has_value() &&
        (!std::isfinite(*weights_scale) || *weights_scale != 1.0F)) {
      return fail("expert_weights_scale (must be 1.0 when present)");
    }
    config.expert_weights_scale = 1.0F;

    const auto shared_count = GetMetadataUint32(prefix + "expert_shared_count");
    if (shared_count.has_value() && *shared_count != 0U) {
      return fail("expert_shared_count (must be 0)");
    }
    if (config.expert_shared_feed_forward_length != 0U) {
      return fail("expert_shared_feed_forward_length (must be 0)");
    }

    const auto logit_scale = GetMetadataFloat32(prefix + "logit_scale");
    if (!logit_scale.has_value() || !std::isfinite(*logit_scale) ||
        *logit_scale != 1.0F) {
      return fail("logit_scale (must be 1.0)");
    }
    config.logit_scale = *logit_scale;
  }

  if (superroc::core::IsModelFamily(
          config.architecture, superroc::core::ModelFamilyId::kInkling2Loop)) {
    // INK: every architectural key is required. The struct defaults are
    // Qwen's, so a missing key must never be inherited: inkling2_loop files
    // carry no rope.freq_base, and a default theta would be invisible here.
    const auto fail = [error_msg](std::string_view key) {
      if (error_msg != nullptr) {
        *error_msg =
            "inkling2_loop is missing or has an invalid " + std::string(key);
      }
      return std::nullopt;
    };
    if (HasMtpTensors() || embedded_mtp_layers.value_or(0U) != 0U) {
      if (error_msg != nullptr) {
        *error_msg = "inkling2_loop does not support MTP";
      }
      return std::nullopt;
    }
    config.inkling2 = true;
    config.attn_sinks = true;
    config.moe_sigmoid_bias = true;
    config.num_layers = total_layers;
    config.mtp_num_layers = 0;
    // No RoPE anywhere: the sliding_window_pattern below is a window flag, not
    // a RoPE flag.
    config.rotary_dim = 0;
    config.full_attention_interval = 1;

    // Uniform per-layer head arrays: llama.cpp keeps a per-layer array; the
    // chassis wants one pair. A non-uniform file refuses.
    const auto heads = GetMetadataUintArray(prefix + "attention.head_count");
    const auto kv_heads =
        GetMetadataUintArray(prefix + "attention.head_count_kv");
    if (heads.empty() || heads.size() != total_layers) {
      return fail("attention.head_count");
    }
    if (kv_heads.empty() || kv_heads.size() != total_layers) {
      return fail("attention.head_count_kv");
    }
    for (std::uint32_t i = 0; i < total_layers; ++i) {
      if (heads[i] != heads[0]) {
        return fail("attention.head_count (not uniform)");
      }
      if (kv_heads[i] != kv_heads[0]) {
        return fail("attention.head_count_kv (not uniform)");
      }
    }
    config.num_attention_heads = static_cast<std::uint32_t>(heads[0]);
    config.num_key_value_heads = static_cast<std::uint32_t>(kv_heads[0]);

    const auto embedding = GetMetadataUint32(prefix + "embedding_length");
    const auto feed_forward = GetMetadataUint32(prefix + "feed_forward_length");
    if (!embedding.has_value() || *embedding == 0U) {
      return fail("embedding_length");
    }
    if (!feed_forward.has_value() || *feed_forward == 0U) {
      return fail("feed_forward_length");
    }
    const auto key_len = GetMetadataUint32(prefix + "attention.key_length");
    const auto value_len = GetMetadataUint32(prefix + "attention.value_length");
    const auto key_len_swa =
        GetMetadataUint32(prefix + "attention.key_length_swa");
    const auto value_len_swa =
        GetMetadataUint32(prefix + "attention.value_length_swa");
    if (!key_len.has_value() || *key_len == 0U || (*key_len % 2U) != 0U) {
      return fail("attention.key_length");
    }
    if (!value_len.has_value() || *value_len != *key_len) {
      return fail("attention.value_length");
    }
    if (!key_len_swa.has_value() || *key_len_swa != *key_len) {
      return fail("attention.key_length_swa");
    }
    if (!value_len_swa.has_value() || *value_len_swa != *key_len) {
      return fail("attention.value_length_swa");
    }
    config.head_dim = *key_len;

    const auto eps =
        GetMetadataFloat32(prefix + "attention.layer_norm_rms_epsilon");
    if (!eps.has_value() || !std::isfinite(*eps) || !(*eps > 0.0F)) {
      return fail("attention.layer_norm_rms_epsilon");
    }
    config.norm_eps_pre = *eps;
    config.norm_eps_post = *eps;

    if (config.expert_count == 0U || config.expert_used_count == 0U ||
        config.expert_used_count > config.expert_count) {
      return fail("expert_count / expert_used_count");
    }
    if (config.expert_feed_forward_length == 0U) {
      return fail("expert_feed_forward_length");
    }
    if (config.expert_shared_feed_forward_length != 0U) {
      return fail(
          "expert_shared_feed_forward_length (inkling2 has no shared "
          "expert)");
    }

    const auto rope_dim = GetMetadataUint32(prefix + "rope.dimension_count");
    if (rope_dim.has_value() && *rope_dim != 0U) {
      return fail("rope.dimension_count (inkling2 has no RoPE)");
    }

    const auto window = GetMetadataUint32(prefix + "attention.sliding_window");
    if (!window.has_value() || *window == 0U) {
      return fail("attention.sliding_window");
    }
    config.swa_window = *window;

    const auto pattern =
        GetMetadataUintArray(prefix + "attention.sliding_window_pattern");
    if (pattern.size() != config.num_layers ||
        config.num_layers > config.use_rope.size()) {
      return fail(
          "attention.sliding_window_pattern length must equal "
          "block_count");
    }
    for (std::uint32_t i = 0; i < config.num_layers; ++i) {
      if (pattern[i] > 1U) {
        return fail("attention.sliding_window_pattern is not boolean");
      }
      config.use_rope[i] = pattern[i] == 0U ? 0U : 1U;
    }

    const auto l_cache = GetMetadataUint32(prefix + "shortconv.l_cache");
    if (!l_cache.has_value() || *l_cache < 2U || *l_cache > 8U) {
      return fail("shortconv.l_cache");
    }
    config.conv_width = *l_cache;

    const auto weights_scale =
        GetMetadataFloat32(prefix + "expert_weights_scale");
    if (!weights_scale.has_value() || !std::isfinite(*weights_scale) ||
        !(*weights_scale > 0.0F)) {
      return fail("expert_weights_scale");
    }
    config.expert_weights_scale = *weights_scale;

    const auto situ = GetMetadataFloat32(prefix + "activation.situ_beta");
    const auto situ_linear =
        GetMetadataFloat32(prefix + "activation.situ_linear_beta");
    if (!situ.has_value() || !std::isfinite(*situ) || !(*situ > 0.0F)) {
      return fail("activation.situ_beta");
    }
    if (!situ_linear.has_value() || !std::isfinite(*situ_linear) ||
        !(*situ_linear > 0.0F)) {
      return fail("activation.situ_linear_beta");
    }
    config.situ_beta = *situ;
    config.situ_linear_beta = *situ_linear;

    const auto mix_block = GetMetadataUint32(prefix + "attn_res.block_size");
    if (!mix_block.has_value() || *mix_block == 0U) {
      return fail("attn_res.block_size");
    }
    config.mix_block_size = *mix_block;

    const auto softcap = GetMetadataFloat32(prefix + "final_logit_softcapping");
    if (!softcap.has_value() || !std::isfinite(*softcap) ||
        !(*softcap > 0.0F)) {
      return fail("final_logit_softcapping");
    }
    config.final_softcap = *softcap;

    const auto rel_dims =
        GetMetadataUint32(prefix + "attention.relative_length");
    const auto rel_extent =
        GetMetadataUint32(prefix + "attention.relative_extent");
    const auto rel_clip =
        GetMetadataFloat32(prefix + "attention.relative_clip");
    const auto qk_clip = GetMetadataFloat32(prefix + "attention.qk_clip");
    if (!rel_dims.has_value() || *rel_dims == 0U) {
      return fail("attention.relative_length");
    }
    if (!rel_extent.has_value() || *rel_extent == 0U) {
      return fail("attention.relative_extent");
    }
    if (!rel_clip.has_value() || !std::isfinite(*rel_clip) ||
        !(*rel_clip > 0.0F)) {
      return fail("attention.relative_clip");
    }
    if (!qk_clip.has_value() || !std::isfinite(*qk_clip) ||
        !(*qk_clip > 0.0F)) {
      return fail("attention.qk_clip");
    }
    config.relative_dims = *rel_dims;
    config.relative_extent = *rel_extent;
    config.relative_clip = *rel_clip;
    config.qk_clip = *qk_clip;

    const auto log_alpha =
        GetMetadataFloat32(prefix + "attention.log_scale_alpha");
    const auto log_floor =
        GetMetadataFloat32(prefix + "attention.log_scale_floor");
    if (!log_alpha.has_value() || !std::isfinite(*log_alpha) ||
        *log_alpha < 0.0F) {
      return fail("attention.log_scale_alpha");
    }
    if (!log_floor.has_value() || !std::isfinite(*log_floor) ||
        !(*log_floor > 0.0F)) {
      return fail("attention.log_scale_floor");
    }
    config.log_scale_alpha = *log_alpha;
    config.log_scale_floor = *log_floor;

    const auto unpadded = GetMetadataUint32(prefix + "vocab_size_unpadded");
    if (!unpadded.has_value() || *unpadded == 0U ||
        *unpadded > config.vocab_size) {
      return fail("vocab_size_unpadded (must not exceed vocab_size)");
    }
    config.vocab_size_unpadded = *unpadded;

    // The padded width: the tensor-derived `vocab_size` and the explicit key
    // must agree, or the embedding and the output head disagree.
    if (const auto vocab_key = GetMetadataUint32(prefix + "vocab_size");
        vocab_key.has_value() && *vocab_key != config.vocab_size) {
      return fail("vocab_size (disagrees with token_embd.weight)");
    }

    const auto loop_start = GetMetadataUint32(prefix + "loop.start");
    const auto loop_end = GetMetadataUint32(prefix + "loop.end");
    const auto loop_count = GetMetadataUint32(prefix + "loop.count");
    const auto loop_rank = GetMetadataUint32(prefix + "loop.gate_rank");
    const auto loop_varying = GetMetadataBool(prefix + "loop.varying");
    if (!loop_start.has_value() || *loop_start == 0U) {
      return fail("loop.start");
    }
    if (!loop_end.has_value() || *loop_end <= *loop_start ||
        *loop_end > config.num_layers) {
      return fail("loop.end");
    }
    if (!loop_count.has_value() || *loop_count < 2U) {
      return fail("loop.count");
    }
    if (!loop_rank.has_value() || *loop_rank == 0U) {
      return fail("loop.gate_rank");
    }
    if (loop_varying.has_value() && *loop_varying) {
      return fail("loop.varying (a varying loop is not supported)");
    }
    config.loop_start = *loop_start;
    config.loop_end = *loop_end;
    config.loop_count = *loop_count;
    config.loop_gate_rank = *loop_rank;
    config.loop_varying = loop_varying.has_value() && *loop_varying;
    // A fixed loop needs at least two passes, its core must sit on block
    // boundaries (checked in IsValidQwen), and the slot count must stay inside
    // the fixed arrays.
    if (config.LoopSlotCount() > config.use_rope.size()) {
      return fail("loop slots exceed the maximum of 128");
    }
  }

  if (superroc::core::IsModelFamily(config.architecture,
                                    superroc::core::ModelFamilyId::kLlama)) {
    // LLAMA: a plain dense transformer. Every architectural key is required:
    // the struct defaults are Qwen's, so a missing key must never be inherited.
    if (HasMtpTensors() || embedded_mtp_layers.value_or(0U) != 0U) {
      if (error_msg != nullptr) {
        *error_msg = "llama does not support MTP";
      }
      return std::nullopt;
    }
    if (config.is_moe) {
      if (error_msg != nullptr) {
        *error_msg = "llama does not support MoE (expert_count must be 0)";
      }
      return std::nullopt;
    }
    const auto fail = [error_msg](std::string_view key) {
      if (error_msg != nullptr) {
        *error_msg = "llama is missing or has an invalid " + std::string(key);
      }
      return std::nullopt;
    };
    const auto block_count = GetMetadataUint32(prefix + "block_count");
    const auto embedding = GetMetadataUint32(prefix + "embedding_length");
    const auto feed_forward = GetMetadataUint32(prefix + "feed_forward_length");
    const auto heads = GetMetadataUint32(prefix + "attention.head_count");
    const auto kv_heads = GetMetadataUint32(prefix + "attention.head_count_kv");
    const auto key_len = GetMetadataUint32(prefix + "attention.key_length");
    const auto value_len = GetMetadataUint32(prefix + "attention.value_length");
    const auto rope_dim = GetMetadataUint32(prefix + "rope.dimension_count");
    const auto context = GetMetadataUint32(prefix + "context_length");
    const auto vocab = GetMetadataUint32(prefix + "vocab_size");
    const auto eps =
        GetMetadataFloat32(prefix + "attention.layer_norm_rms_epsilon");
    const auto theta = GetMetadataFloat32(prefix + "rope.freq_base");
    if (!block_count.has_value() || *block_count == 0U) {
      return fail("block_count");
    }
    if (!embedding.has_value() || *embedding == 0U) {
      return fail("embedding_length");
    }
    if (!feed_forward.has_value() || *feed_forward == 0U) {
      return fail("feed_forward_length");
    }
    if (!heads.has_value() || *heads == 0U) {
      return fail("attention.head_count");
    }
    if (!kv_heads.has_value() || *kv_heads == 0U || *kv_heads > *heads ||
        (*heads % *kv_heads) != 0U) {
      return fail("attention.head_count_kv");
    }
    if (!key_len.has_value() || *key_len == 0U || (*key_len % 2U) != 0U ||
        !value_len.has_value() || *value_len != *key_len) {
      return fail("attention.key_length / attention.value_length");
    }
    if (!rope_dim.has_value() || *rope_dim != *key_len) {
      return fail("rope.dimension_count");
    }
    // LLAMA: decode runs Flint split-K attention, which refuses
    // head_dim != 128 and GQA groups over 8. Refuse those files at load
    // instead of throwing on the first decode token.
    if (*key_len != 128U) {
      return fail("attention.key_length (llama requires head_dim 128)");
    }
    if ((*heads / *kv_heads) > 8U) {
      return fail("attention.head_count_kv (llama GQA group over 8)");
    }
    if (!context.has_value() || *context == 0U) {
      return fail("context_length");
    }
    if (!vocab.has_value() || *vocab == 0U) {
      return fail("vocab_size");
    }
    if (!eps.has_value() || !std::isfinite(*eps) || !(*eps > 0.0F)) {
      return fail("attention.layer_norm_rms_epsilon");
    }
    if (!theta.has_value() || !std::isfinite(*theta) || !(*theta > 0.0F)) {
      return fail("rope.freq_base");
    }
    if (const auto* token_embd = FindTensor("token_embd.weight");
        token_embd != nullptr &&
        token_embd->ElementCount() !=
            static_cast<std::uint64_t>(*vocab) * *embedding) {
      return fail("token_embd.weight shape vs vocab_size * embedding_length");
    }

    config.llama = true;
    config.num_layers = *block_count;
    config.hidden_size = *embedding;
    config.intermediate_size = *feed_forward;
    config.num_attention_heads = *heads;
    config.num_key_value_heads = *kv_heads;
    config.head_dim = *key_len;
    config.rotary_dim = *rope_dim;
    config.context_length = *context;
    config.vocab_size = *vocab;
    config.norm_eps_pre = *eps;
    config.norm_eps_post = *eps;
    config.rope_theta = *theta;
    // Every layer is full causal attention with adjacent-pair (NORM) RoPE.
    config.full_attention_interval = 1;
    config.rope_variant = superroc::core::RopeVariant::kNorm;
    config.attn_gate_mode = superroc::core::AttnGateMode::kFused;
    config.mtp_num_layers = 0;
    config.is_moe = false;
    config.attn_sinks = false;
    // LLAMA: sliding-window attention and scaled RoPE are not
    // implemented; a file declaring them would generate silently wrong
    // output under full causal attention, so refuse it at load.
    if (const auto window =
            GetMetadataUint32(prefix + "attention.sliding_window");
        window.has_value() && *window != 0U) {
      return fail("attention.sliding_window");
    }
    if (const auto scaling = GetMetadataString(prefix + "rope.scaling.type");
        scaling.has_value() && *scaling != "none") {
      return fail("rope.scaling.type");
    }
    config.swa_window = 0;
    if (config.num_layers > config.use_rope.size()) {
      return fail("block_count");
    }
    for (std::uint32_t i = 0; i < config.num_layers; ++i) {
      config.use_rope[i] = 1U;
    }
  }

  // 6. Validate configuration against Qwen3.5/3.8 structural rules
  if (!config.IsValidQwen()) {
    if (error_msg != nullptr) {
      *error_msg = "Model config failed Qwen structural validation (head_dim=" +
                   std::to_string(config.head_dim) +
                   ", layers=" + std::to_string(config.num_layers) + ")";
    }
    return std::nullopt;
  }

  return config;
}

}  // namespace superroc::core
