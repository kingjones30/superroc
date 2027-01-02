#include "src/models/qwen/hip/detail/visit_weights.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

#include "src/core/env.hpp"
#include "src/core/hip/local_vram.hpp"
#include "src/models/flint/hip/flint_fp5.hpp"
#include "src/models/glimmer/glimmer_profile.hpp"
#include "src/models/glimmer/hip/glimmer_fp5.hpp"
#include "src/models/llama/spm_tokenizer.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/hip/dense_fp5.hpp"
#include "src/models/qwen/hip/detail/plan_weights.hpp"
#include "src/models/qwen/hip/detail/split_weights.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/fp4_launch.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/qwen_fp4_f16_gate.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"

namespace superroc::hip {
namespace {

void ReleaseWeightRegions(std::vector<QwenGpuWeightRegion>& regions) noexcept {
  for (auto& region : regions) {
    if (region.owns_device_copy) {
      (void)hipFree(region.device_data);
    } else if (region.registered_in_place != nullptr) {
      // Reader-owned repack buffer: unregister only, never munmap. The
      // reader (QwenGpuModel::reader_) outlives the regions.
      (void)hipHostUnregister(region.registered_in_place);
    } else if (region.host_copy != nullptr) {
      (void)hipHostUnregister(region.host_copy);
      (void)munmap(region.host_copy, region.size);
    }
    region = {};
  }
}

void CopyMappedWeights(const core::GgufMappedRegion& source, void* copy) {
  constexpr std::size_t kChunkBytes = 16ULL << 20;
  const auto chunks =
      source.size / kChunkBytes + (source.size % kChunkBytes != 0);
  std::atomic<std::size_t> next{0};
  std::atomic<int> failure{0};
  auto copy_chunk = [&] {
    while (failure.load(std::memory_order_relaxed) == 0) {
      const auto index = next.fetch_add(1, std::memory_order_relaxed);
      if (index >= chunks)
        break;
      const auto offset = index * kChunkBytes;
      const auto bytes = std::min(kChunkBytes, source.size - offset);
      auto* input = const_cast<std::uint8_t*>(
                        static_cast<const std::uint8_t*>(source.data)) +
                    offset;
      if (madvise(input, bytes, MADV_POPULATE_READ) != 0) {
        failure.store(errno, std::memory_order_relaxed);
        break;
      }
      std::memcpy(static_cast<std::uint8_t*>(copy) + offset, input, bytes);
      // The immutable copy now owns these resident bytes. Keep the original
      // mapping valid for the reader without retaining its populated PTEs.
      (void)madvise(input, bytes, MADV_DONTNEED);
    }
  };
  {
    std::vector<std::jthread> workers;
    for (std::size_t i = 1; i < std::min<std::size_t>(16, chunks); ++i)
      workers.emplace_back(copy_chunk);
    copy_chunk();
  }
  if (const auto error = failure.load(); error != 0)
    throw std::system_error(error, std::generic_category(),
                            "cannot read mapped Qwen weights");
}

[[nodiscard]] hipError_t MapRegisteredRegion(
    const core::GgufMappedRegion& source, QwenGpuWeightRegion& destination) {
  if (source.anonymous) {
    // Reader-owned repack buffer: register in place, no host copy. The
    // reader outlives the regions, so ReleaseWeightRegions only unregisters.
    void* pinned = const_cast<void*>(source.data);
    const auto register_error = hipHostRegister(
        pinned, source.size, hipHostRegisterMapped | hipHostRegisterReadOnly);
    if (register_error != hipSuccess) {
      return register_error;
    }
    void* device_data = nullptr;
    const auto pointer_error = hipHostGetDevicePointer(&device_data, pinned, 0);
    if (pointer_error != hipSuccess) {
      (void)hipHostUnregister(pinned);
      return pointer_error;
    }
    destination = {.host_data = source.data,
                   .device_data = device_data,
                   .host_copy = nullptr,
                   .size = source.size,
                   .registered_in_place = pinned};
    return hipSuccess;
  }
  void* host_copy = mmap(nullptr, source.size, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (host_copy == MAP_FAILED)
    return hipErrorOutOfMemory;
  const auto unmap = [&](void* pointer) { (void)munmap(pointer, source.size); };
  std::unique_ptr<void, decltype(unmap)> owned_copy(host_copy, unmap);
  (void)madvise(host_copy, source.size, MADV_HUGEPAGE);
  CopyMappedWeights(source, host_copy);
  const auto register_error = hipHostRegister(
      host_copy, source.size, hipHostRegisterMapped | hipHostRegisterReadOnly);
  if (register_error != hipSuccess)
    return register_error;

  void* device_data = nullptr;
  const auto pointer_error =
      hipHostGetDevicePointer(&device_data, host_copy, 0);
  if (pointer_error != hipSuccess) {
    (void)hipHostUnregister(host_copy);
    return pointer_error;
  }

  destination = {.host_data = source.data,
                 .device_data = device_data,
                 .host_copy = owned_copy.release(),
                 .size = source.size};
  return hipSuccess;
}

// On a large VRAM split a second host copy can starve the prompt cache.
// Check physical RAM so transient host pressure cannot trigger a copy.
bool PreferInklingDevice(std::span<const core::GgufMappedRegion> regions) {
  const long pages = sysconf(_SC_PHYS_PAGES);
  const long size = sysconf(_SC_PAGESIZE);
  if (pages <= 0 || size <= 0)
    return false;
  const auto page_size = static_cast<std::size_t>(size);
  if (static_cast<std::size_t>(pages) > placement::Unlimited / page_size)
    return false;
  std::size_t free = 0, total = 0;
  if (hipMemGetInfo(&free, &total) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  const auto host = static_cast<std::size_t>(pages) * page_size;
  return free <= total && placement::PreferDeviceCopies(regions, host, free);
}

[[nodiscard]] bool CreateWeightRegions(
    const core::GgufReader& reader, bool inkling,
    std::vector<QwenGpuWeightRegion>& weight_regions, std::string* error_msg) {
  const auto source_regions = reader.GetMappedRegions();
  if (source_regions.empty()) {
    if (error_msg != nullptr) {
      *error_msg = "GGUF reader has no mapped weight regions";
    }
    return false;
  }

  const bool local = RequiresLocalVram();
  if (local) {
    std::size_t available = 0, total = 0;
    if (hipMemGetInfo(&available, &total) != hipSuccess) {
      if (error_msg)
        *error_msg = "Cannot query free VRAM for GGUF weights";
      return false;
    }
    for (const auto& region : source_regions) {
      if (region.size > available) {
        if (error_msg)
          *error_msg =
              "GGUF shards exceed free device VRAM. Choose a smaller file.";
        return false;
      }
      available -= region.size;
    }
  }
  const bool carved = inkling && !local && PreferInklingDevice(source_regions);
  bool prefer = carved;
  weight_regions.resize(source_regions.size());
  for (std::size_t i = 0; i < source_regions.size(); ++i) {
    const auto& source = source_regions[i];
    auto& destination = weight_regions[i];
    hipError_t map_error;
    try {
      if (local || (prefer && !source.anonymous)) {
        void* data = nullptr;
        map_error = hipMalloc(&data, source.size);
        if (!local && map_error == hipErrorOutOfMemory) {
          // The heap may have changed since the check. Keep earlier shards
          // and map this one and the rest through the original APU path.
          (void)hipGetLastError();
          prefer = false;
          map_error = MapRegisteredRegion(source, destination);
        } else if (map_error == hipSuccess) {
          map_error =
              hipMemcpy(data, source.data, source.size, hipMemcpyHostToDevice);
          if (map_error == hipSuccess) {
            destination = {.host_data = source.data,
                           .device_data = data,
                           .size = source.size,
                           .owns_device_copy = true};
          } else {
            (void)hipFree(data);
          }
        }
      } else {
        map_error = MapRegisteredRegion(source, destination);
      }
    } catch (const std::exception& e) {
      ReleaseWeightRegions(weight_regions);
      if (error_msg)
        *error_msg = e.what();
      return false;
    }
    if (destination.device_data == nullptr) {
      ReleaseWeightRegions(weight_regions);
      if (error_msg != nullptr) {
        *error_msg = "Failed to make GGUF shard " + std::to_string(i) +
                     " GPU-visible: " + hipGetErrorString(map_error);
      }
      return false;
    }
  }
  if (carved) {
    std::size_t device = 0, mapped = 0;
    for (const auto& region : weight_regions) {
      if (region.owns_device_copy)
        device += region.size;
      else if (region.host_copy)
        mapped += region.size;
    }
    std::fprintf(stderr,
                 "[placement] inkling_carveout gpu_shard_bytes=%zu "
                 "host_copy_bytes=%zu fallback=%d\n",
                 device, mapped, !prefer);
  }
  return true;
}

[[nodiscard]] bool RemapTensor(
    models::QwenTensorRef& tensor,
    std::span<const QwenGpuWeightRegion> regions) noexcept {
  if (tensor.empty()) {
    return true;
  }
  const auto tensor_address = reinterpret_cast<std::uintptr_t>(tensor.data);
  for (const auto& region : regions) {
    const auto region_address =
        reinterpret_cast<std::uintptr_t>(region.host_data);
    if (tensor_address >= region_address) {
      const auto offset = tensor_address - region_address;
      const std::size_t encoded_bytes = tensor.EncodedSizeBytes();
      if (offset < region.size && encoded_bytes != 0 &&
          encoded_bytes <= region.size - offset) {
        tensor.data =
            static_cast<const std::uint8_t*>(region.device_data) + offset;
        tensor.available_bytes = region.size - offset;
        return true;
      }
    }
  }
  return false;
}

bool ValidPrefix(const models::QwenModelWeights& w, unsigned n) {
  return !n || (n < w.layers.size() && !w.config.is_moe &&
                w.config.architecture == "qwen35" &&
                w.config.full_attention_interval);
}

}  // namespace

void PrintWeightPlan(const core::GgufReader& reader, unsigned cpu_layers) {
  std::string error;
  auto w = models::QwenModelWeights::LoadFromGguf(reader, &error);
  if (!w)
    throw std::runtime_error(error);
  if (!ValidPrefix(*w, cpu_layers))
    throw std::invalid_argument(
        "CPU layers require dense qwen35 and at least one GPU block");
  SplitWeights split(w->layers.size(), cpu_layers);
  if (!VisitWeights(*w, [&](models::QwenTensorRef& t, std::size_t group) {
        return split.Collect(t, group, reader.GetMappedRegions());
      }))
    throw std::runtime_error("tensor outside mapped GGUF storage");
  split.Calculate(true);
  std::puts(
      "Estimate for primary weights only. KV cache, scratch and sidecars need "
      "additional memory.");
}

QwenGpuModel::QwenGpuModel(
    std::shared_ptr<const core::GgufReader> reader,
    models::QwenModelWeights weights,
    std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
    std::vector<QwenGpuWeightRegion> weight_regions,
    std::shared_ptr<models::qwen::vision::Encoder> vision,
    std::shared_ptr<const models::llama::SpmTokenizer> llama_tokenizer,
    std::shared_ptr<models::glimmer::vision::Encoder> glimmer_vision,
    unsigned cpu_layers, std::shared_ptr<models::minicpmo::Media> media)
    : reader_(std::move(reader)),
      weights_(std::move(weights)),
      cpu_layers_(cpu_layers),
      tokenizer_(std::move(tokenizer)),
      llama_tokenizer_(std::move(llama_tokenizer)),
      weight_regions_(std::move(weight_regions)),
      vision_(std::move(vision)),
      glimmer_vision_(std::move(glimmer_vision)),
      media_(std::move(media)) {}

QwenGpuModel::~QwenGpuModel() {
  ReleaseWeightRegions(weight_regions_);
}

detail::QwenTwoStageHead* QwenGpuModel::TwoStageHead(std::size_t beside,
                                                     hipStream_t stream) const {
  std::call_once(two_stage_once_, [&] {
    two_stage_ = detail::QwenTwoStageHead::Create(weights_, beside, stream);
  });
  return two_stage_.get();
}

std::size_t QwenGpuModel::GetResidentBytes() const noexcept {
  std::size_t total = vision_ ? vision_->ResidentBytes() : 0;
  if (two_stage_)
    total += two_stage_->bytes();
  if (media_)
    total += media_->ResidentBytes();
  if (glimmer_vision_)
    total += glimmer_vision_->ResidentBytes();
  for (const auto& region : weight_regions_) {
    if (region.size > std::numeric_limits<std::size_t>::max() - total) {
      return std::numeric_limits<std::size_t>::max();
    }
    total += region.size;
  }
  return total;
}

std::shared_ptr<const QwenGpuModel> QwenGpuModel::CreateFromGguf(
    std::shared_ptr<const core::GgufReader> reader, std::string* error_msg,
    std::shared_ptr<models::qwen::vision::Encoder> vision,
    std::shared_ptr<models::glimmer::vision::Encoder> glimmer_vision,
    unsigned cpu_layers, std::shared_ptr<models::minicpmo::Media> media) {
  if (reader == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "GGUF reader must not be null";
    }
    return nullptr;
  }

  auto weights_opt = models::QwenModelWeights::LoadFromGguf(*reader, error_msg);
  if (!weights_opt.has_value()) {
    return nullptr;
  }
  // GLIMMER: ROCmFP5 matrices read prompts on the F16 route only.
  if (weights_opt->config.attention_only && GlimmerHasFp5(*weights_opt) &&
      !models::glimmer::ResolveProfileBool(
          "SUPERROC_GLIMMER_F16_PREFILL",
          models::glimmer::kGlimmerFamilyProfile.f16_prefill)) {
    if (error_msg != nullptr) {
      *error_msg =
          "muse-glimmer files with Q5_0_ROCMFP5 matrices need the F16 prompt "
          "route: SUPERROC_GLIMMER_F16_PREFILL=0 switches it off";
    }
    return nullptr;
  }
  // Dense hybrid files with ROCmFP5 matrices read prompts on the F16 route
  // only.
  if (!weights_opt->config.attention_only && DenseHasFp5(*weights_opt) &&
      models::qwen::ParseQwenFp4F16PrefillMode(
          ::superroc::core::GetEnv("SUPERROC_QWEN_FP4_F16_PREFILL")) ==
          models::qwen::kQwenFp4F16PrefillOff) {
    if (error_msg != nullptr) {
      *error_msg =
          "qwen files with Q5_0_ROCMFP5 matrices need the F16 prompt route: "
          "SUPERROC_QWEN_FP4_F16_PREFILL=0 switches it off";
    }
    return nullptr;
  }

  std::shared_ptr<const models::llama::SpmTokenizer> llama_tokenizer;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer;
  if (weights_opt->config.llama) {
    auto spm = models::llama::SpmTokenizer::FromGguf(*reader, error_msg);
    if (!spm.has_value()) {
      return nullptr;
    }
    llama_tokenizer =
        std::make_shared<const models::llama::SpmTokenizer>(std::move(*spm));
  } else {
    if (!tokenization::QwenChatTemplate::ValidateGgufTemplate(*reader,
                                                              error_msg)) {
      return nullptr;
    }
    tokenizer = tokenization::QwenTokenizer::CreateFromGguf(*reader, error_msg);
    if (!tokenizer)
      return nullptr;
  }

  std::vector<QwenGpuWeightRegion> weight_regions;
  const auto count = weights_opt->layers.size();
  if (!ValidPrefix(*weights_opt, cpu_layers)) {
    if (error_msg)
      *error_msg =
          "CPU layers require dense qwen35 and at least one remaining GPU "
          "block";
    return nullptr;
  }
  SplitWeights split(count, cpu_layers);
  if (!split.Active() &&
      !CreateWeightRegions(*reader, weights_opt->config.inkling2,
                           weight_regions, error_msg)) {
    return nullptr;
  }

  const bool remapped = VisitWeights(
      *weights_opt, [&](models::QwenTensorRef& t, std::size_t group) {
        if (split.Active())
          return split.Collect(t, group, reader->GetMappedRegions());
        return RemapTensor(t, weight_regions);
      });
  if (!remapped) {
    ReleaseWeightRegions(weight_regions);
    if (error_msg != nullptr) {
      *error_msg = "A Qwen tensor does not belong to any mapped GGUF shard";
    }
    return nullptr;
  }

  if (split.Active()) {
    try {
      split.Upload(weight_regions);
    } catch (const std::exception& e) {
      ReleaseWeightRegions(weight_regions);
      if (error_msg)
        *error_msg = std::string("Layer placement failed: ") + e.what();
      return nullptr;
    }
  }
  std::shared_ptr<const tokenization::QwenTokenizer> shared_tokenizer(
      std::move(tokenizer));
  return std::make_shared<const QwenGpuModel>(
      std::move(reader), std::move(*weights_opt), std::move(shared_tokenizer),
      std::move(weight_regions), std::move(vision), std::move(llama_tokenizer),
      std::move(glimmer_vision), cpu_layers, std::move(media));
}

namespace {

// Capture must not perform the first allocation for any FP4 tensor. ROCmFP5
// tensors code their input in the same slots.
bool ModelHasRocmFp4Tensors(const models::QwenModelWeights& weights) {
  return !VisitWeights(weights, [](const auto& tensor, std::size_t) {
    return tensor.empty() ||
           !(IsRocmFp4(tensor.type) || IsGlimmerFp5(tensor.type));
  });
}

// Rows of the widest width the small-m pair holds after load.
std::size_t SmallMRows(const models::QwenModelWeights& weights) {
  if (IsDenseFp5(weights.output.type)) {
    return kDenseFp5Piece;
  }
  if (FlintHasFp5(weights)) {
    return kFlintFp5Rows;
  }
  return GlimmerHasFp5(weights) ? kGlimmerFp5Piece : 4;
}

}  // namespace

// Load-time attach for one executor stream, called from the
// QwenGpuExecutor constructor (raw-constructed executors never pass through
// Create). Sizes and failure handling mirror Create's pre-warm below: every
// buffer of the attached set is allocated and warmed here, outside any
// capture, so the first step can neither hipMalloc nor decline to a
// different arithmetic than the executor that owns set 0. The warm calls run
// unconditionally (each is a cheap no-op once its sizes are covered) because
// a reused pre-sized set may never have been warmed: configure() grows the
// table without warming, and only Create pre-warms, so a raw-constructed
// executor reusing a pre-sized set would otherwise hipMalloc mid-capture.
void AttachAndWarmRocmFp4ExecutorSet(hipStream_t stream,
                                     const models::QwenModelWeights& weights,
                                     const core::ModelConfig& config) {
  if (!ModelHasRocmFp4Tensors(weights)) {
    return;
  }
  const std::size_t wide =
      std::max<std::size_t>({config.hidden_size, config.intermediate_size,
                             config.ssm_inner_size, config.AttentionSize()});
  const std::size_t wk = (wide + 31) / 32 * 32;
  (void)superroc_fp4_slot_stream_attach_grow(stream, __func__, 0);
  (void)WarmupRocmFp4Slots(wk, stream);
  const std::size_t hs_elems =
      std::max(config.expert_used_count * config.expert_feed_forward_length,
               config.expert_shared_feed_forward_length);
  const std::size_t hs_m_elems =
      4 * std::max(config.expert_used_count * config.expert_feed_forward_length,
                   config.expert_shared_feed_forward_length);
  const std::size_t m_total = std::max<std::size_t>(
      {SmallMRows(weights) * wk, (hs_m_elems + 31) / 32 * 32});
  if (superroc_fp4_slots_warm_moe(
          static_cast<int>(hs_elems), static_cast<int>(hs_m_elems),
          static_cast<int>(m_total)) != SUPERROC_FP4_OK) {
    DiscardRocmFp4Warmup();
  }
  if (!RocmFp4SwigluScratchWarm(config.intermediate_size)) {
    DiscardRocmFp4Warmup();
  }
}

std::unique_ptr<QwenGpuExecutor> QwenGpuExecutor::Create(
    std::shared_ptr<const QwenGpuModel> model, std::string* error_msg,
    std::uint32_t max_context, QwenExecutionPolicy policy) {
  if (model == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "Qwen GPU model must not be null";
    }
    return nullptr;
  }

  const auto& config = model->GetConfig();
  // LLAMA: apply the llama policy centrally here so every creator
  // (serve, prompt, bench) gets it, not only the serve runner.
  if (config.llama) {
    ApplyLlamaExecutionPolicy(policy);
  }
  // SUPERROC_KV8=1 opts a single-session dense seat into the
  // int8 KV. Family overrides above already forced fp32 where required; only
  // a surviving f16 policy on a dense (non-llama/flint/lfm2/attention-only)
  // model is upgraded. One executor owns one session's arena, so creation
  // assumes one session; multi-session batch decode refuses int8 arenas at
  // dispatch (K1 fail-closed).
  if (policy.kv_cache_storage == QwenKvCacheStorage::kFp16 && !config.llama &&
      !config.flint && !config.lfm2 && !config.attention_only) {
    policy.kv_cache_storage =
        ResolveKv8CacheStorage(config, /*session_count=*/1);
  }
  const std::uint32_t model_context =
      config.context_length > 0 ? config.context_length : max_context;
  if (max_context == 0 || max_context > model_context) {
    if (error_msg != nullptr) {
      *error_msg = "Requested GPU context exceeds the model context length";
    }
    return nullptr;
  }

  // Pre-grow the copied Ling FP4 GEMV slots and the fused
  // SwiGLU scratch before the first decode graph capture: both allocate
  // lazily, and an allocation inside an active capture poisons it.
  // rv27 fix 1: only a model that actually carries a type-100/101 tensor pays
  // this, so stock seats (IQ4_XS, Q4_K_XL, Q8_0, BF16) spend zero extra load
  // time and pin no extra device memory. rv27 fix 2: if the load-time scratch
  // grow fails, drop the slot warm mark as well - every FP4 intercept then
  // declines and the sub16 fallback serves the step, so a captured step
  // can never reach a lazy allocation.
  if (ModelHasRocmFp4Tensors(model->GetWeights())) {
    const std::size_t wide =
        std::max<std::size_t>({config.hidden_size, config.intermediate_size,
                               config.ssm_inner_size, config.AttentionSize()});
    const std::size_t wk = (wide + 31) / 32 * 32;
    (void)WarmupRocmFp4Slots(wk, nullptr);
    // Size every set's MoE scratch from the config maxima (the
    // single-token hs covers the routed and shared experts; the m-pair covers
    // 4-token input quants and hs quants), and the SwiGLU pair for every set.
    const std::size_t hs_elems =
        std::max(config.expert_used_count * config.expert_feed_forward_length,
                 config.expert_shared_feed_forward_length);
    // The small-m scratch serves the shared expert too
    // (expert_ffn_shared_m grows moe_hs_m to n_tokens * shared_ff, n <= 4),
    // so cover it exactly like the single-token group above.
    const std::size_t hs_m_elems =
        4 *
        std::max(config.expert_used_count * config.expert_feed_forward_length,
                 config.expert_shared_feed_forward_length);
    const std::size_t m_total = std::max<std::size_t>(
        {SmallMRows(model->GetWeights()) * wk, (hs_m_elems + 31) / 32 * 32});
    if (superroc_fp4_slots_warm_moe(
            static_cast<int>(hs_elems), static_cast<int>(hs_m_elems),
            static_cast<int>(m_total)) != SUPERROC_FP4_OK) {
      DiscardRocmFp4Warmup();
    }
    if (!RocmFp4SwigluScratchWarm(config.intermediate_size)) {
      DiscardRocmFp4Warmup();
    }
  }
  // K-quant routed experts use the mmq tier; init it once at load.
  // The expert/shexp tensors themselves stay plain device copies via Remap.
  {
    bool need_mmq = false;
    for (const auto& layer : model->GetWeights().layers) {
      if (layer.moe_kquant) {
        need_mmq = true;
        break;
      }
    }
    if (need_mmq && qfn_mmq_init(0) != 0) {
      if (error_msg != nullptr) {
        *error_msg = "qwen35moe K-quant expert tier init failed";
      }
      return nullptr;
    }
  }
  auto executor =
      std::make_unique<QwenGpuExecutor>(std::move(model), max_context, policy);
  // This executor's stream owns one slot set for the session's life
  // (detached in ~QwenGpuExecutor). The load-time entry grows
  // the table when no set is free (a second backend, or a reload with
  // another session count), so this never refuses below the cap; for an
  // FP4 model the constructor already attached this stream and this only
  // re-resolves it, while a stock model (no FP4 tensors, ctor skipped)
  // still owns its set without paying any warmup.
  (void)superroc_fp4_slot_stream_attach_grow(executor->arena_.stream, __func__,
                                             0);
  return executor;
}

std::unique_ptr<QwenGpuExecutor> QwenGpuExecutor::CreateFromGguf(
    std::shared_ptr<const core::GgufReader> reader, std::string* error_msg,
    std::uint32_t max_context, QwenExecutionPolicy policy,
    unsigned cpu_layers) {
  auto model = QwenGpuModel::CreateFromGguf(std::move(reader), error_msg, {},
                                            {}, cpu_layers);
  if (model == nullptr) {
    return nullptr;
  }
  return Create(std::move(model), error_msg, max_context, policy);
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
