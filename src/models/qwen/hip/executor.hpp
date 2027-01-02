#ifndef SUPERROC_MODELS_QWEN_HIP_EXECUTOR_HPP_
#define SUPERROC_MODELS_QWEN_HIP_EXECUTOR_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "src/core/model_config.hpp"
#include "src/core/quant/stock_experts.hpp"
#include "src/models/glimmer/hip/glimmer_npu.hpp"
#include "src/models/inkling2/hip/inkling2_decode.hpp"
#include "src/models/inkling2/inkling2_state.hpp"
#include "src/models/qwen/forward.hpp"
#include "src/models/qwen/generator.hpp"
#include "src/models/qwen/hip/qw_npu.hpp"
#include "src/models/qwen/state.hpp"
#include "src/models/qwen/tokenizer.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include "src/core/hip/detail/hip_graph_decode_executor.hpp"
#include "src/models/glimmer/vision/device_input.hpp"
#include "src/models/minicpmo/media.hpp"
#include "src/models/qwen/hip/detail/prompt_pass.hpp"
#include "src/models/qwen/hip/detail/prompt_pass_row.hpp"
#include "src/models/qwen/hip/detail/two_stage_head.hpp"
#include "src/models/qwen/hip/detail/verify_debug.hpp"
#include "src/models/qwen/hip/execution_policy.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/recurrent_rows.hpp"
#include "src/models/qwen/hip/ops/ssm.hpp"
#include "src/models/qwen/hip/ops/token.hpp"
#include "src/models/qwen/vision/device_input.hpp"

namespace superroc::models::llama {
class SpmTokenizer;
}

namespace superroc::hip {

/// Prompt rows that one pair of pieces takes (SUPERROC_PROMPT_PAIR), or 0 for a
/// family that reads its prompt one piece at a time. `with_npu` is whether the
/// executor that reads the prompt has the NPU: the pair is the default for it
/// alone, not for an executor that only shares the process with one. A caller
/// that cannot ask its executor passes whether the process has one, which
/// stays on the safe side of the answer.
[[nodiscard]] std::size_t QwenPromptPairRows(const core::ModelConfig& config,
                                             bool with_npu);

class HipblasLtGemm;
class QwenGpuExecutor;

/// Page-locked host buffer for the prompt hidden captures. Grows by doubling,
/// never shrinks, and releases its pages with its owner, so a long-lived
/// server reuses one pinned region instead of faulting a fresh pageable
/// vector (and paying the pageable copy's host stall) on every request. Only
/// the growing sequence operations the capture paths use are provided.
class PinnedHostBuffer {
public:
  PinnedHostBuffer() = default;
  PinnedHostBuffer(const PinnedHostBuffer&) = delete;
  PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
  PinnedHostBuffer(PinnedHostBuffer&& other) noexcept { Swap(other); }
  PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept {
    if (this != &other) {
      Release();
      Swap(other);
    }
    return *this;
  }
  ~PinnedHostBuffer() { Release(); }

  [[nodiscard]] float* data() noexcept { return data_; }
  [[nodiscard]] const float* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
  [[nodiscard]] float* begin() noexcept { return data_; }
  [[nodiscard]] const float* begin() const noexcept { return data_; }
  [[nodiscard]] float* end() noexcept {
    return data_ == nullptr ? nullptr : data_ + size_;
  }
  [[nodiscard]] const float* end() const noexcept {
    return data_ == nullptr ? nullptr : data_ + size_;
  }

  void clear() noexcept { size_ = 0; }
  void reserve(std::size_t count) {
    if (count > capacity_) {
      Grow(count);
    }
  }
  /// Room for `count` and no more, for a count that no later call passes.
  void reserve_exactly(std::size_t count) {
    if (count > capacity_) {
      Move(count);
    }
  }
  void resize(std::size_t count) {
    if (count > capacity_) {
      Grow(count);
    }
    size_ = count;
  }

  /// Appends `[first, last)`; the capture paths only ever insert at end().
  template<typename InputIt>
  void insert(float* position, InputIt first, InputIt last) {
    (void)position;
    for (; first != last; ++first) {
      if (size_ == capacity_) {
        Grow(size_ + 1);
      }
      data_[size_++] = *first;
    }
  }

private:
  void Swap(PinnedHostBuffer& other) noexcept {
    std::swap(data_, other.data_);
    std::swap(size_, other.size_);
    std::swap(capacity_, other.capacity_);
  }
  void Release() noexcept {
    if (data_ != nullptr) {
      (void)hipHostFree(data_);
    }
    data_ = nullptr;
    size_ = 0;
    capacity_ = 0;
  }
  void Grow(std::size_t count) {
    std::size_t capacity = capacity_ == 0 ? 1 : capacity_;
    while (capacity < count) {
      capacity *= 2;
    }
    Move(capacity);
  }
  void Move(std::size_t capacity) {
    void* fresh = nullptr;
    if (hipHostMalloc(&fresh, capacity * sizeof(float), 0) != hipSuccess) {
      throw std::bad_alloc();
    }
    if (data_ != nullptr && size_ != 0) {
      std::memcpy(fresh, data_, size_ * sizeof(float));
    }
    if (data_ != nullptr) {
      (void)hipHostFree(data_);
    }
    data_ = static_cast<float*>(fresh);
    capacity_ = capacity;
  }

  float* data_{nullptr};
  std::size_t size_{0};
  std::size_t capacity_{0};
};

/// Most tokens one draft may carry into a verification: a verification item
/// holds the anchor token and the drafted ones, eight in all.
inline constexpr std::uint32_t kQwenMaxDraftTokens = 7;

struct QwenGpuBatchItem {
  QwenGpuExecutor* executor{nullptr};
  tokenization::TokenId token_id{0};
  std::uint32_t position{0};
};

struct QwenGpuVerificationItem {
  QwenGpuExecutor* executor{nullptr};
  std::span<const tokenization::TokenId> tokens;
  std::uint32_t position{0};
  bool capture_logits{false};
};

struct QwenSampledVerificationResult {
  tokenization::TokenId token{0};
  bool accepted{false};
};

struct QwenGpuWeightRegion {
  // Original reader address for tensor offsets; host_copy owns GPU-visible
  // immutable bytes, backed by transparent huge pages when available.
  const void* host_data{nullptr};
  void* device_data{nullptr};
  void* host_copy{nullptr};
  std::size_t size{0};
  // Reader-owned anonymous repack buffer registered in place (never munmapped
  // here; the reader that owns it outlives the regions).
  void* registered_in_place{nullptr};
  bool owns_device_copy{false};
};

struct QwenGpuMemoryUsage {
  std::size_t request_state_bytes{0};
  std::size_t temporary_scratch_bytes{0};

  [[nodiscard]] std::size_t TotalBytes() const noexcept {
    return request_state_bytes + temporary_scratch_bytes;
  }
};

/// LLAMA: llama decodes/prefills require the fp32 KV cache. Central
/// override applied by QwenGpuExecutor::Create, factored out so CPU tests can
/// verify the policy without a loaded GPU model.
inline void ApplyLlamaExecutionPolicy(QwenExecutionPolicy& policy) {
  policy.kv_cache_storage = QwenKvCacheStorage::kFp32;
  policy.fuse_qk_norm_rope_kv = false;
  policy.glimmer_fp16_kv = true;
}

/// Immutable GPU-visible Qwen model resources shared by executor sessions.
class QwenGpuModel {
public:
  QwenGpuModel(
      std::shared_ptr<const core::GgufReader> reader,
      models::QwenModelWeights weights,
      std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
      std::vector<QwenGpuWeightRegion> weight_regions,
      std::shared_ptr<models::qwen::vision::Encoder> vision = {},
      std::shared_ptr<const models::llama::SpmTokenizer> llama_tokenizer = {},
      std::shared_ptr<models::glimmer::vision::Encoder> glimmer_vision = {},
      unsigned cpu_layers = 0,
      std::shared_ptr<models::minicpmo::Media> media = {});
  ~QwenGpuModel();

  QwenGpuModel(const QwenGpuModel&) = delete;
  QwenGpuModel& operator=(const QwenGpuModel&) = delete;
  QwenGpuModel(QwenGpuModel&&) = delete;
  QwenGpuModel& operator=(QwenGpuModel&&) = delete;

  [[nodiscard]] static std::shared_ptr<const QwenGpuModel> CreateFromGguf(
      std::shared_ptr<const core::GgufReader> reader,
      std::string* error_msg = nullptr,
      std::shared_ptr<models::qwen::vision::Encoder> vision = {},
      std::shared_ptr<models::glimmer::vision::Encoder> glimmer_vision = {},
      unsigned cpu_layers = 0,
      std::shared_ptr<models::minicpmo::Media> media = {});

  [[nodiscard]] const std::shared_ptr<models::qwen::vision::Encoder>&
  VisionEncoder() const noexcept {
    return vision_;
  }
  [[nodiscard]] const std::shared_ptr<models::glimmer::vision::Encoder>&
  GlimmerVisionEncoder() const noexcept {
    return glimmer_vision_;
  }
  [[nodiscard]] const std::shared_ptr<models::minicpmo::Media>& MediaEncoders()
      const noexcept {
    return media_;
  }
  [[nodiscard]] const models::QwenModelWeights& GetWeights() const noexcept {
    return weights_;
  }
  // LLAMA: llama models carry no Qwen tokenizer; fail loudly instead
  // of dereferencing null.
  [[nodiscard]] const tokenization::QwenTokenizer& GetTokenizer() const {
    if (tokenizer_ == nullptr) {
      throw std::logic_error(
          "llama model has no Qwen tokenizer; use GetLlamaTokenizer()");
    }
    return *tokenizer_;
  }
  [[nodiscard]] const models::llama::SpmTokenizer* GetLlamaTokenizer()
      const noexcept {
    return llama_tokenizer_.get();
  }
  [[nodiscard]] const core::GgufReader& GetReader() const noexcept {
    return *reader_;
  }
  /// The model file's reader, shared: an MTP block inside the model file is
  /// bound through it.
  [[nodiscard]] std::shared_ptr<const core::GgufReader> ShareReader()
      const noexcept {
    return reader_;
  }
  [[nodiscard]] const core::ModelConfig& GetConfig() const noexcept {
    return weights_.config;
  }
  [[nodiscard]] unsigned CpuLayers() const noexcept { return cpu_layers_; }
  /// The model's two-stage output head, made at the first call (`beside`:
  /// device bytes that must stay free), or null.
  [[nodiscard]] detail::QwenTwoStageHead* TwoStageHead(
      std::size_t beside, hipStream_t stream) const;
  /// The same one if a session has made it, else null.
  [[nodiscard]] const detail::QwenTwoStageHead* MadeTwoStageHead()
      const noexcept {
    return two_stage_.get();
  }
  [[nodiscard]] std::size_t GetWeightRegionCount() const noexcept {
    return weight_regions_.size();
  }
  [[nodiscard]] std::size_t GetResidentBytes() const noexcept;

private:
  // Keep the mapped GGUF storage alive until every registered region is
  // released.
  std::shared_ptr<const core::GgufReader> reader_;
  models::QwenModelWeights weights_;
  unsigned cpu_layers_;
  std::shared_ptr<const tokenization::QwenTokenizer> tokenizer_;
  std::shared_ptr<const models::llama::SpmTokenizer> llama_tokenizer_;
  std::vector<QwenGpuWeightRegion> weight_regions_;
  std::shared_ptr<models::qwen::vision::Encoder> vision_;
  std::shared_ptr<models::glimmer::vision::Encoder> glimmer_vision_;
  std::shared_ptr<models::minicpmo::Media> media_;
  mutable std::once_flag two_stage_once_;
  mutable std::unique_ptr<detail::QwenTwoStageHead> two_stage_;
};

/// Attention rows [begin, end) of one snapshot at a pitch of `end - begin`
/// positions: the K block then the V block of every attention plane row (for
/// Inkling 2 the full slots' rows), plus the int8 scale planes. `previous`
/// holds the rows before `begin`, so snapshots of one state share the rows
/// that did not change between them. Immutable once built.
struct QwenGpuKvSegment {
  QwenGpuKvSegment() = default;
  ~QwenGpuKvSegment();
  QwenGpuKvSegment(const QwenGpuKvSegment&) = delete;
  QwenGpuKvSegment& operator=(const QwenGpuKvSegment&) = delete;

  std::uint32_t begin{0};
  std::uint32_t end{0};
  /// Segments in the chain at capture, this one included.
  std::uint32_t depth{1};
  bool resident{false};
  void* rows{nullptr};
  void* scales{nullptr};
  std::shared_ptr<const QwenGpuKvSegment> previous;
  // A resident segment tracks the prefix without keeping its rows alive.
  std::weak_ptr<const QwenGpuKvSegment> behind;

  [[nodiscard]] std::shared_ptr<const QwenGpuKvSegment> Before()
      const noexcept {
    return resident ? behind.lock() : previous;
  }
};

class QwenGpuSnapshot final {
public:
  ~QwenGpuSnapshot();
  [[nodiscard]] bool Resident() const noexcept { return resident_; }

  QwenGpuSnapshot(const QwenGpuSnapshot&) = delete;
  QwenGpuSnapshot& operator=(const QwenGpuSnapshot&) = delete;
  QwenGpuSnapshot(QwenGpuSnapshot&&) = delete;
  QwenGpuSnapshot& operator=(QwenGpuSnapshot&&) = delete;

  [[nodiscard]] std::size_t PayloadBytes() const noexcept {
    return payload_bytes_ + vision_layout_.images.size() *
                                sizeof(models::qwen::vision::ImageGrid);
  }
  [[nodiscard]] std::uint32_t ValidContext() const noexcept {
    return valid_context_;
  }
  [[nodiscard]] QwenKvCacheStorage KvStorage() const noexcept {
    return kv_storage_;
  }
  /// First attention row this snapshot's own segment holds; the rows before
  /// it are shared with an earlier snapshot. Zero for a full snapshot.
  [[nodiscard]] std::uint32_t KvSharedRows() const noexcept {
    return kv_ != nullptr ? kv_->begin : 0;
  }
  /// Every KV segment on the kv_ and kv_window_ chains (through `previous`),
  /// each with the rows and scales bytes the payload counts for it. The
  /// cache charges one segment once however many snapshots hold it.
  void AppendKvSegments(
      std::vector<std::pair<const void*, std::size_t>>&) const;
  [[nodiscard]] QwenRecurrentStateStorage RecurrentStateStorage()
      const noexcept {
    return recurrent_state_storage_;
  }
  [[nodiscard]] std::size_t CompactPayloadBytes() const;
  /// Offset and length of each run of attention rows in the compact payload
  /// that a longer conversation continues: one per plane, layer and head.
  [[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>>
  CompactGrowingRows() const;
  [[nodiscard]] std::size_t SerializeCompact(
      std::span<std::uint8_t> destination) const;
  [[nodiscard]] static models::qwen::vision::RopeLayout ReadRopeLayout(
      std::span<const std::uint8_t> payload);

private:
  QwenGpuSnapshot() = default;

  // The attention rows [0, valid_context_): f32 head-major, f16 or int8
  // token-major in the arena's storage (kv_storage_), K then V, and for int8
  // the fp16 scale planes (one value per 32 elements, K then V). A window
  // compact snapshot (compact_swa_) keeps its own layout in one segment.
  // Null when the model has no attention rows.
  std::shared_ptr<const QwenGpuKvSegment> kv_;
  // Incremental window-compact snapshot (compact_chain_): kv_ chains only
  // the full-attention layers' rows (one block of KV-head rows per full
  // layer, layers in order) and kv_window_ holds every sliding-window
  // layer's kept rows, K planes then V planes, layers in order.
  std::shared_ptr<const QwenGpuKvSegment> kv_window_;
  bool resident_{false};
  bool compact_chain_{false};
  // kv_'s plane geometry: rows per plane and bytes per position of a row.
  std::size_t kv_plane_rows_{0};
  std::size_t kv_position_bytes_{0};
  void* d_ssm_conv_{nullptr};
  void* d_ssm_deltanet_{nullptr};
  // INKLING2 snapshot stores: the full slots' rows [0, valid) in kv_ (a K
  // block then a V block, F16 halves, matching the loop's planes); the local
  // slots' last min(valid, window) ring rows per slot in position order as
  // a K block then a V block (F16, restored onto the same ring rows); the
  // per-slot conv state (F32). The chassis recurrent fields stay null.
  void* d_inkling_ring_{nullptr};
  void* d_inkling_conv_{nullptr};
  bool is_inkling_{false};
  std::uint32_t inkling_full_slots_{0};
  std::uint32_t inkling_local_slots_{0};
  std::uint32_t inkling_window_{0};
  std::uint32_t inkling_ring_rows_{0};
  std::uint32_t inkling_head_dim_{0};
  std::size_t inkling_conv_floats_per_slot_{0};
  // The loop slots' conv state bytes of this snapshot's payload, computed
  // from the config at capture (the loop slot count is not in the header).
  std::size_t inkling_conv_bytes_{0};
  std::size_t kv_elements_per_plane_{0};
  std::size_t conv_elements_{0};
  std::size_t deltanet_elements_{0};
  std::size_t conv_elements_per_layer_{0};
  std::size_t deltanet_elements_per_layer_{0};
  // Window-compact device snapshot. When true, kv_->rows holds per layer
  // only the kept window (swa_windows_[l] recent positions, 0 = full layer)
  // at swa_plane_offsets_[l] bytes into each plane; swa_plane_bytes_ is one
  // plane's size. kv_elements_per_plane_ keeps full-layout semantics for the
  // unchanged host compact path.
  bool compact_swa_{false};
  std::vector<std::uint32_t> swa_windows_;
  std::vector<std::uint64_t> swa_plane_offsets_;
  std::size_t swa_plane_bytes_{0};
  // GLIMMER compact ring snapshot: packed K then V blocks of the kept rows
  // per layer in position order, head-major [kvh][kept][head_dim] floats,
  // plus each layer's absolute start position, kept rows and ring width.
  bool glimmer_ring_{false};
  void* d_glimmer_kv_{nullptr};
  std::size_t glimmer_plane_elements_{0};
  std::vector<std::uint32_t> glimmer_starts_;
  std::vector<std::uint32_t> glimmer_kept_;
  std::vector<std::uint32_t> glimmer_rows_;
  std::uint32_t num_layers_{0};
  std::uint32_t attention_layers_{0};
  std::uint32_t full_attention_interval_{0};
  std::uint32_t kv_width_{0};
  std::uint32_t max_context_{0};
  std::uint32_t valid_context_{0};
  std::size_t payload_bytes_{0};
  QwenKvCacheStorage kv_storage_{QwenKvCacheStorage::kFp32};
  QwenRecurrentStateStorage recurrent_state_storage_{
      QwenRecurrentStateStorage::kFp32};

  friend class QwenGpuArena;
  friend class QwenGpuExecutor;
  models::qwen::vision::RopeLayout vision_layout_;
};

/// Shared decode-lifetime workspaces over stable arena allocations.
struct QwenDecodeScratch {
  std::span<float> hidden;
  std::span<float> normed;
  std::span<float> logits;
  std::span<hip_bfloat16> bf16;
  std::span<hip_bfloat16> weight_bf16;
  std::span<std::uint32_t> prompt_tokens;

  /// Aliases the first element of QwenSsmScratch::alpha. It is legal only
  /// after all layer execution has completed, during the sampling/output epoch.
  std::span<std::uint32_t> sampled_token;
  /// The half-precision input rows of a check with more than kQwenVerifyRows
  /// rows, see VerifyHalfBytes.
  std::span<std::uint16_t> verify_half;
};

struct QwenAttentionScratch {
  std::span<float> q;
  std::span<float> k;
  std::span<float> v;
  std::span<float> output;
  std::span<float> split_k;
};

struct QwenSsmScratch {
  std::span<float> qkv;
  std::span<float> conv_out;
  std::span<float> gate;
  std::span<float> out;
  std::span<float> alpha;
  std::span<float> beta;
};

struct QwenFfnScratch {
  std::span<float> gate;
  std::span<float> up;
  std::span<float> activation;
  std::span<float> out;
};

/// Typed non-owning capability views over stable Qwen GPU arena allocations.
/// The nested aggregates carry element counts without owning memory or changing
/// any address used by kernels or graph capture.
struct QwenGpuScratchView {
  QwenDecodeScratch decode;
  QwenAttentionScratch attention;
  QwenSsmScratch ssm;
  QwenFfnScratch ffn;
};

// The widest input of a check's products.
[[nodiscard]] inline std::size_t VerifyHalfInputWidth(
    const core::ModelConfig& config) noexcept {
  return std::max<std::size_t>({config.hidden_size, config.intermediate_size,
                                config.AttentionSize(), config.ssm_inner_size});
}

// The half-precision rows of a long check; none for a model whose checks do
// not go past kQwenVerifyRows or take another pass.
[[nodiscard]] inline std::size_t VerifyHalfBytes(
    const core::ModelConfig& config) noexcept {
  if (!DenseQwen(config) || VerificationRows(config) <= kQwenVerifyRows)
    return 0;
  return kQwenDenseVerifyRows * VerifyHalfInputWidth(config) *
         sizeof(std::uint16_t);
}

// The weight formats with a half-precision product.
[[nodiscard]] inline bool HalfVerifyTypeSupported(
    core::GgmlType type) noexcept {
  return type == core::GgmlType::kQ8_0 || detail::IsNativeWmmaQuant(type);
}

// Whether the large products of every layer have that form. The recurrence's
// two small ones may stay in single precision.
[[nodiscard]] inline bool HalfVerifyProductsSupported(
    const models::QwenModelWeights& weights) noexcept {
  for (const auto& layer : weights.layers) {
    for (const auto* tensor :
         {&layer.attn_q, &layer.attn_k, &layer.attn_v, &layer.attn_qkv,
          &layer.attn_gate, &layer.attn_output, &layer.ssm_out, &layer.ffn_gate,
          &layer.ffn_up, &layer.ffn_down}) {
      if (!tensor->empty() && !HalfVerifyTypeSupported(tensor->type))
        return false;
    }
  }
  return true;
}

static_assert(std::is_trivially_copyable_v<QwenDecodeScratch>);
static_assert(std::is_trivially_copyable_v<QwenAttentionScratch>);
static_assert(std::is_trivially_copyable_v<QwenSsmScratch>);
static_assert(std::is_trivially_copyable_v<QwenFfnScratch>);
static_assert(std::is_trivially_copyable_v<QwenGpuScratchView>);
static_assert(std::is_same_v<decltype(QwenDecodeScratch::sampled_token),
                             std::span<std::uint32_t>>);

template<typename T>
[[nodiscard]] constexpr T* OffsetIfPresent(T* pointer,
                                           std::size_t offset) noexcept {
  return pointer == nullptr ? nullptr : pointer + offset;
}

/// Preallocated, zero-allocation GPU execution arena on gfx1151.
class QwenGpuArena {
public:
  // Eight DFlash2 taps (the 9B drafters) plus the final MTP layer when both
  // stay current.
  static constexpr std::size_t kMaxTargetLayerTaps = 9;
  /// Rows whose K-quant expert buffers a session holds at once.
  static constexpr std::size_t kMoeSlotRows = 512;

  explicit QwenGpuArena(
      const core::ModelConfig& config, std::uint32_t max_context = 4096,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production());
  ~QwenGpuArena();

  QwenGpuArena(const QwenGpuArena&) = delete;
  QwenGpuArena& operator=(const QwenGpuArena&) = delete;
  QwenGpuArena(QwenGpuArena&&) noexcept;
  QwenGpuArena& operator=(QwenGpuArena&&) noexcept;

  void Reset();
  /// Leading rows of the fp16 KV mirror that match the fp32 cache; casts
  /// advance it and RestoreState clamps it to the saved position.
  [[nodiscard]] std::uint32_t GlimmerKvF16ValidRows() const noexcept {
    return glimmer_kv_f16_valid_rows_;
  }
  void SetGlimmerKvF16ValidRows(std::uint32_t rows) noexcept {
    glimmer_kv_f16_valid_rows_ = rows;
  }
  /// Pins the live recurrent state for rollback. Neither save nor restore
  /// copies anything: the state lives in one of two buffers, and the first
  /// pass after either call reads the pinned buffer and writes the other one.
  void SaveState(std::uint32_t valid_context);
  void RestoreState();
  /// Names the buffers one recurrent-state pass reads and writes. Call exactly
  /// once per forward, replay or prefill pass, before its first launch; every
  /// launch of the pass then writes `*_out`, so the pinned buffer survives
  /// until the next SaveState.
  [[nodiscard]] QwenRecurrentStateIo BeginRecurrentWrite();
  /// Gives a state that can stay behind a log its logs. True when one is new: a
  /// captured step has its absence in it.
  [[nodiscard]] bool PrepareRecurrentLog();
  /// A pass of `rows` rows at `position` whose recurrent state stays where it
  /// is, see RecurrentRows. Only after CanLogRecurrence; other passes go
  /// through BeginRecurrentWrite. Can queue work on `stream`.
  [[nodiscard]] RecurrentLogPass BeginRecurrentLogPass(std::uint32_t position,
                                                       std::uint32_t rows,
                                                       hipStream_t stream);
  [[nodiscard]] bool CanLogRecurrence(std::uint32_t rows) const noexcept {
    return recurrent_log_.learned != nullptr && rows != 0 &&
           rows <= kRecurrentPassRows;
  }
  /// After RestoreState: counts `rows` rows of the logged passes since
  /// SaveState as kept. False when they are not in the log.
  [[nodiscard]] bool KeepLoggedRows(std::uint32_t position, std::uint32_t rows);
  /// Writes the recurrent state back with the rows that only the logs have.
  /// Before anything that reads or writes it another way.
  void SettleRecurrentState(hipStream_t stream);
  /// A recurrent layer's states and logs, by its index among those.
  [[nodiscard]] RecurrentRows LoggedLayer(std::size_t index) const noexcept;
  /// Where the state stands, in GPU memory: what captured steps read.
  [[nodiscard]] RecurrentPlace* RecurrentPlaceOnGpu() const noexcept {
    return recurrent_log_.on_gpu.get();
  }
  /// Buffer indices of the most recent BeginRecurrentWrite or
  /// BeginRecurrentLogPass, for graph keys.
  [[nodiscard]] std::uint64_t RecurrentIoIdentity() const noexcept;
  [[nodiscard]] bool BeginSsmReplayCapture();
  /// Takes the log that a check writes now, before any graph is recorded.
  void ReserveSsmReplayLog();
  void DisableSsmReplayCapture();
  void MarkSsmReplayPosition(std::uint32_t position) noexcept;
  [[nodiscard]] bool CanReplaySsmPosition(
      std::uint32_t position) const noexcept;
  [[nodiscard]] SsmReplayCapture GetSsmReplayCapture() const noexcept;
  [[nodiscard]] bool IsSsmReplayCaptureActive() const noexcept {
    return replay_capture_active_;
  }
  [[nodiscard]] const float* GetReplayQkv(std::uint32_t layer,
                                          std::uint32_t position) const;
  [[nodiscard]] const float* GetReplayAlpha(std::uint32_t layer,
                                            std::uint32_t position) const;
  [[nodiscard]] const float* GetReplayBeta(std::uint32_t layer,
                                           std::uint32_t position) const;

  float* d_hidden{nullptr};
  float* d_normed{nullptr};
  float* d_q{nullptr};
  float* d_k{nullptr};
  float* d_v{nullptr};
  float* d_attn_out{nullptr};
  float* d_ffn_gate{nullptr};
  float* d_ffn_up{nullptr};
  float* d_ffn_act{nullptr};
  float* d_ffn_out{nullptr};
  float* d_ssm_qkv{nullptr};
  float* d_conv_out{nullptr};
  float* d_ssm_gate{nullptr};
  float* d_ssm_out{nullptr};
  float* d_alpha_buf{nullptr};
  float* d_beta_buf{nullptr};
  // opt-c170-deltanet-rowsplit prologue scratch: 3 floats per (token, key head)
  // for the k/q norms and the unnormalized k . q, and 2 floats per (token,
  // value head) for the decay and beta gates.
  float* d_ssm_kq_scales{nullptr};
  float* d_ssm_alpha_beta{nullptr};
  float* d_logits{nullptr};
  /// The decode step leaves the head's input in `normed` and stops there:
  /// the caller runs the head itself.
  bool defer_output_head{false};
  void* d_attention_kv_f16{nullptr};
  // Q8_0-block KV planes, live only under kInt8. The int8
  // plane uses EXACTLY the f16 plane's element offsets (1 byte per element, K
  // then V); the scale plane holds one fp16 value per 32 elements at index
  // element_offset / 32 (K then V).
  void* d_attention_kv_i8{nullptr};
  void* d_attention_kv_scale{nullptr};
  // Persistent WMMA packed-KV workspace (see EnsureWmmaPackedWorkspace).
  // Per layer l: K plane then V plane of wmma_packed_rows_ rows per KV head.
  void* d_wmma_packed_k{nullptr};
  void* d_wmma_packed_v{nullptr};
  float* d_kv_cache{nullptr};
  // Token-major fp16 K then V, same element count as d_kv_cache. Null
  // unless policy.glimmer_fp16_kv. Ling leaves this null.
  void* d_glimmer_kv_f16{nullptr};
  // K2 int8: token-major int8 K then V (2 halves of plane int8 elements) plus
  // one float scale per (half, layer, pos, kv head). Null unless the
  // SUPERROC_FLINT_KV8_DECODE switch is on (Flint only).
  void* d_flint_kv8_values{nullptr};
  float* d_flint_kv8_scales{nullptr};
  // Mirrors of the live recurrent buffers (see BeginRecurrentWrite); reassigned
  // whenever the live buffer changes, so snapshots and resets read and write
  // the current state without knowing about the rollback pair.
  float* d_ssm_conv_state{nullptr};
  void* d_ssm_deltanet_state{nullptr};
  std::uint32_t* d_prompt_tokens{nullptr};
  // Flint mirrored-ring slot words staged beside d_prompt_tokens (one per
  // pass row): the slot a ringed window layer stores at, while d_pos keeps
  // the true position for RoPE and the split counts. Null unless the config
  // is Flint (allocated with the same capacity as d_prompt_tokens).
  std::uint32_t* d_flint_ring_slot{nullptr};
  float* d_target_layer_features{nullptr};

  hipStream_t stream{nullptr};
  hipblasHandle_t hipblas_handle{nullptr};
  std::unique_ptr<HipblasLtGemm> hipblaslt_gemm;
  void* d_scratch_bf16{nullptr};
  float* d_split_k_attention{nullptr};
  hip_bfloat16* d_weights_bf16{nullptr};
  void* d_scratch_q8_act{nullptr};
  // Half-precision rows of a long check; null unless the model keeps it.
  void* d_verify_half{nullptr};
  // KAT S3/S4: qwen35moe MoE scratch (allocated only when config_.is_moe).
  float* d_moe_logits{nullptr};
  float* d_lfm2_attn_partial{nullptr};
  // Muse Glimmer split-K verify: one device position word per verify row (8
  // words; allocated only when config_.attention_only).
  std::uint32_t* d_glimmer_split_pos{nullptr};
  // GLIMMER prompt staging for sliding-window rings: fp32 K/V head-major
  // planes then fp16 K/V token-major planes of max(W + max_batch - 1,
  // max_context) rows. Null unless the model has a compact ring.
  float* d_glimmer_kv_stage{nullptr};
  std::uint32_t glimmer_stage_rows_{0};
  // Flint: load-time F16 copy of every layer's MoE router matrix,
  // [num_layers][expert_count][hidden_size] halves (layer l at byte offset
  // l * expert_count * hidden_size * 2). Filled once by
  // PrepareFlintRouterF16 before any step, by Inkling 2's first prompt pass
  // with SUPERROC_INK_ROUTER_F16=1; null unless the copy is live.
  void* d_flint_router_f16{nullptr};
  // Flint prompt path, per session (no process-global mutable scratch).
  // F16 activation scratch (batch*k halves), grown as needed, never freed.
  void* d_flint_f16_scratch{nullptr};
  std::size_t flint_f16_scratch_elems{0};
  // Cast-once record: the scratch holds the cast of flint_cast_src
  // [flint_cast_batch x k=flint_cast_elems/flint_cast_batch].
  const float* flint_cast_src{nullptr};
  std::size_t flint_cast_batch{0};
  std::size_t flint_cast_elems{0};
  bool flint_cast_valid{false};
  // Side-stream overlap (SUPERROC_FLINT_SIDE): one stream plus reusable
  // events per session, created lazily on first use.
  hipStream_t flint_side_stream{nullptr};
  hipEvent_t flint_side_event[2]{nullptr, nullptr};
  // Two-float diagnosis buffer for the MOE_F16_CHECK stats.
  float* d_flint_check{nullptr};
  int* d_moe_ids{nullptr};
  float* d_moe_weights{nullptr};
  float* d_moe_sig{nullptr};
  int* d_moe_zero_ids{nullptr};
  float* d_moe_y{nullptr};
  float* d_moe_shexp_y{nullptr};
  // K-quant MoE scratch (allocated only when a moe_kquant layer
  // exists). slot_y [R][used][hidden], gate_e/up_e [R][used][expert_ff],
  // shexp_h [R][shexp_ff]; R covers the largest sub-chunk (512).
  float* d_moe_slot_y{nullptr};
  float* d_moe_gate_e{nullptr};
  float* d_moe_up_e{nullptr};
  float* d_moe_shexp_h{nullptr};
  // batched prefill shared expert gate/act [max_batch][moe_ffs].
  float* d_moe_shexp_gate{nullptr};
  float* d_moe_shexp_act{nullptr};
  // INKLING2: the loop's own caches. d_inkling_kv holds the full slots'
  // linear K planes, then their V planes, then the local slots' ring K planes
  // and V planes (head-major, see inkling2::KvGeometry). The planes store
  // F16 halves (see inkling2_decode.hip I5A.2); the float* type is legacy,
  // so snapshot/checkpoint code must size and offset in halves, never in
  // floats. d_inkling_conv holds slot_count * conv-state floats.
  // d_inkling_scratch is one decode step's transient workspaces.
  float* d_inkling_kv{nullptr};
  float* d_inkling_conv{nullptr};
  float* d_inkling_scratch{nullptr};
  std::size_t d_inkling_scratch_elements{0};
  // S2 decode-attention last-block counters (one uint32 per kv head, zeroed
  // at creation and on Reset). Per arena so two sessions' launches never share
  // a counter.
  std::uint32_t* d_inkling_s2_done{nullptr};
  // SUPERROC_INK_KV8_FULL=1: an int8 shadow of only the 8
  // full-attention slots' K/V planes, same [head][row][head_dim] layout, K
  // block then V block (one byte per F16 half). d_inkling_kv8_scales holds the
  // per-(slot, kind, head, row) float scales (absmax/127), K block then V
  // block. Both null unless the switch was on at allocation. The F16 planes
  // stay the only source of truth; every F16 writer and reader is unchanged.
  // inkling_kv8_rows[slot] is the host catch-up counter q_s: rows [0, q_s) of
  // that full slot are quantized. Reset on a new request/snapshot restore
  // (QwenGpuArena::Reset) and clamped back on a speculative rollback
  // (QwenGpuArena::RestoreState).
  std::int8_t* d_inkling_kv8{nullptr};
  float* d_inkling_kv8_scales{nullptr};
  std::array<std::uint32_t, 128> inkling_kv8_rows{};
  // Stock routed-expert scratch (the routed kernels) for expert types the
  // packed paths do not read; sized on first use, freed with the arena.
  quant::StockExpertsHandle stock_experts;
  bool stock_experts_ready{false};

  [[nodiscard]] std::uint32_t GetMaxBatch() const noexcept {
    return max_batch_;
  }
  [[nodiscard]] const core::ModelConfig& Config() const noexcept {
    return config_;
  }
  [[nodiscard]] std::uint32_t GetMaxContext() const noexcept {
    return max_context_;
  }
  [[nodiscard]] std::size_t GetAttentionKvPlaneElements() const noexcept {
    if (config_.UsesCompactKvLayout() || flint_ring_half_ != 0U) {
      return compact_kv_plane_elements_;
    }
    // Qwen27B reaches 2^32 elements per plane at context 262144.
    return static_cast<std::size_t>(config_.FullAttentionLayerCount()) *
           config_.num_key_value_heads * max_context_ * config_.head_dim;
  }
  [[nodiscard]] std::size_t GetLegacyAttentionKvPlaneElements() const noexcept {
    return static_cast<std::size_t>(config_.FullAttentionLayerCount()) *
           config_.num_key_value_heads * max_context_ * config_.head_dim;
  }
  /// GLIMMER compact geometry: rows per layer, this layer's element offset
  /// inside one K/V plane, and whether the layer is a ring. The Flint
  /// mirrored ring reuses the same per-layer arrays (a window layer holds
  /// 2R rows, a full layer max_context) whenever flint_ring_half_ is set.
  [[nodiscard]] std::uint32_t LayerKvRows(std::uint32_t layer) const noexcept {
    if ((config_.UsesCompactKvLayout() || flint_ring_half_ != 0U) &&
        layer < 128U) {
      return glimmer_layer_rows_[layer];
    }
    return max_context_;
  }
  [[nodiscard]] std::size_t LayerKvBase(std::uint32_t layer) const noexcept {
    if ((config_.UsesCompactKvLayout() || flint_ring_half_ != 0U) &&
        layer < 128U) {
      return glimmer_layer_base_[layer];
    }
    return static_cast<std::size_t>(layer) * max_context_ *
           config_.num_key_value_heads * config_.head_dim;
  }
  /// FLINT mirrored ring half R (0 = every layer stays linear at max_context
  /// rows, the layout of today).
  [[nodiscard]] std::uint32_t FlintRingHalf() const noexcept {
    return flint_ring_half_;
  }
  /// FLINT mirrored-ring slot for absolute position `pos` on a window layer:
  /// the linear base of a pass starting at `pos`.
  [[nodiscard]] std::uint32_t FlintRingSlot(std::uint32_t pos) const noexcept {
    if (flint_ring_half_ == 0U) {
      return pos;
    }
    return core::ModelConfig::MirroredRingBase(
        pos, 2U * flint_ring_half_, config_.swa_window, flint_ring_half_);
  }
  /// FLINT mirrored-ring slot for `pos` on `layer` (the position itself for
  /// linear layers), for host-side call sites.
  [[nodiscard]] std::uint32_t FlintRingHostPos(
      std::uint32_t layer, std::uint32_t pos) const noexcept {
    if (flint_ring_half_ != 0U && config_.LayerSwaWindow(layer) != 0U) {
      return FlintRingSlot(pos);
    }
    return pos;
  }
  /// FLINT mirrored ring: per-layer KV view for the attention kernels. A
  /// ringed window layer passes its own base pointers with layer 0,
  /// max_context 2R and the slot positions; every other layer keeps the
  /// whole-plane pointers with its own layer and max_context. The F16 and
  /// int8 planes mirror the fp32 geometry (one half per element, one float
  /// per (row, kv head)); null planes stay null.
  struct FlintRingCacheView {
    float* k;
    float* v;
    void* f16;
    void* i8;
    float* scales;
    std::uint32_t layer;
    std::uint32_t max_context;
    std::size_t plane;
    std::size_t scale_plane;
    const std::uint32_t* pos;
    std::uint32_t ring_rows;
  };
  [[nodiscard]] FlintRingCacheView FlintRingCache(
      std::uint32_t layer, const std::uint32_t* d_pos,
      const std::uint32_t* d_slot) noexcept {
    // Every plane keeps [all K][all V] halves: a layer's V starts one full
    // half plane past its K, ringed or not.
    const std::size_t plane = GetAttentionKvPlaneElements();
    const std::uint32_t ring = flint_ring_half_;
    if (ring != 0U) {
      // With ringed layers the layers have different sizes, so EVERY layer,
      // also one that keeps the whole context, is reached through its own
      // base and never by a layer number times one size.
      const bool ringed = config_.LayerSwaWindow(layer) != 0U;
      const std::size_t base = LayerKvBase(layer);
      const std::size_t rows = LayerKvRows(layer);
      float* k = d_kv_cache + base;
      return {k,
              k + plane,
              d_glimmer_kv_f16 != nullptr
                  ? static_cast<char*>(d_glimmer_kv_f16) + base * 2U
                  : nullptr,
              d_flint_kv8_values != nullptr
                  ? static_cast<char*>(d_flint_kv8_values) + base
                  : nullptr,
              d_flint_kv8_scales != nullptr
                  ? d_flint_kv8_scales + base / config_.head_dim
                  : nullptr,
              0U,
              static_cast<std::uint32_t>(rows),
              plane,
              plane / config_.head_dim,
              ringed ? d_slot : d_pos,
              ringed ? ring : 0U};
    }
    return {d_kv_cache,
            d_kv_cache + plane,
            d_glimmer_kv_f16,
            d_flint_kv8_values,
            d_flint_kv8_scales,
            layer,
            max_context_,
            plane,
            plane / config_.head_dim,
            d_pos,
            0U};
  }
  [[nodiscard]] bool LayerKvRing(std::uint32_t layer) const noexcept {
    return config_.LayerKvRing(layer, max_context_);
  }
  [[nodiscard]] std::size_t GlimmerStagePlaneElements() const noexcept {
    return static_cast<std::size_t>(glimmer_stage_rows_) *
           config_.num_key_value_heads * config_.head_dim;
  }
  [[nodiscard]] float* GlimmerStageFp32() const noexcept {
    return d_glimmer_kv_stage;
  }
  [[nodiscard]] void* GlimmerStageFp16() const noexcept {
    return d_glimmer_kv_stage == nullptr
               ? nullptr
               : static_cast<void*>(d_glimmer_kv_stage +
                                    2U * GlimmerStagePlaneElements());
  }
  /// Persistent WMMA packed-KV workspace: per full-attention layer, one K and
  /// one V plane of [kv head][row][head dim] F16 halves with a fixed row
  /// capacity, so a long prompt's prefill chunks pack only their own rows
  /// and keep the prefix earlier chunks packed (the cache rows they mirror
  /// are immutable). Allocated lazily from the prompt's end position; freed
  /// on Reset and destruction. Returns false when the allocation fails --
  /// prefill then keeps the transient whole-prefix pack.
  [[nodiscard]] bool EnsureWmmaPackedWorkspace(std::uint32_t rows);
  /// Rows per KV head the workspace holds (0 = not allocated).
  [[nodiscard]] std::uint32_t WmmaPackedCapacity() const noexcept {
    return wmma_packed_rows_;
  }
  /// This layer's workspace planes as float spans (F16 halves underneath);
  /// empty spans while the workspace is not allocated.
  [[nodiscard]] std::span<float> WmmaPackedK(
      std::uint32_t attn_layer) const noexcept;
  [[nodiscard]] std::span<float> WmmaPackedV(
      std::uint32_t attn_layer) const noexcept;
  /// The packed-prefix row counter the attention launcher advances; null
  /// when the workspace is not allocated.
  [[nodiscard]] std::uint32_t* WmmaPackedThrough(std::uint32_t attn_layer);
  /// INKLING2: the loop's cache geometry, the local slots' ring width, the
  /// per-slot conv state and the transient scratch of one decode step.
  [[nodiscard]] const models::inkling2::KvGeometry& GetInkling2KvGeometry()
      const noexcept {
    return inkling_kv_;
  }
  [[nodiscard]] std::uint32_t GetInkling2Window() const noexcept {
    return inkling_window_;
  }
  [[nodiscard]] float* GetInkling2ConvState(std::uint32_t slot) const noexcept {
    return d_inkling_conv != nullptr
               ? d_inkling_conv + static_cast<std::size_t>(slot) *
                                      models::inkling2::ConvStateFloats(config_)
               : nullptr;
  }
  [[nodiscard]] models::inkling2::Scratch GetInkling2Scratch() const noexcept {
    return models::inkling2::ScratchAt(config_, max_context_,
                                       d_inkling_scratch);
  }
  [[nodiscard]] QwenRecurrentStateStorage GetRecurrentStateStorage()
      const noexcept {
    return policy_.recurrent_state_storage;
  }
  [[nodiscard]] static QwenGpuMemoryUsage EstimateMemoryUsage(
      const core::ModelConfig& config, std::uint32_t max_context,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production());
  /// Rows of the widest prompt pass, for which the working buffers have room.
  [[nodiscard]] static std::uint32_t PromptRows(
      const core::ModelConfig& config, std::uint32_t max_context,
      const QwenExecutionPolicy& policy);
  /// What EstimateMemoryUsage leaves out, because a session allocates it on
  /// first use or because an option asks for it: the second recurrent state of
  /// a verified draft (`drafts`), the recurrent state of a checkpoint inside
  /// the prompt (`checkpoints`), the prompt's activation scratch of Flint, and
  /// the opt-in int8 key/value planes of Flint and Muse Glimmer.
  [[nodiscard]] static std::size_t EstimateLaterBytes(
      const core::ModelConfig& config, std::uint32_t max_context,
      QwenExecutionPolicy policy, bool drafts, bool checkpoints);
  [[nodiscard]] QwenGpuMemoryUsage GetMemoryUsage() const;
  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      std::uint32_t valid_context) const;
  [[nodiscard]] std::optional<std::size_t> LightSnapshotPayloadBytes(
      std::uint32_t valid_context) const;

  /// Null sources read the live recurrent state. For inkling2 the sources are
  /// the armed prompt-checkpoint buffers (ring, then conv); null reads the
  /// live ring and conv state. Ring rows and conv state are only exact at the
  /// frontier, so a boundary capture must pass its checkpoint buffers.
  [[nodiscard]] std::unique_ptr<QwenGpuSnapshot> SaveSnapshot(
      std::uint32_t valid_context, const void* conv_source = nullptr,
      const void* recurrent_source = nullptr, bool resident = false);
  void RestoreSnapshot(const QwenGpuSnapshot& snapshot);
  void RestoreCompactSnapshot(std::span<const std::uint8_t> payload,
                              std::uint32_t expected_valid_context);
  /// Incremental snapshots (on unless SUPERROC_CACHE_DELTA=0): a
  /// snapshot copies only the attention rows past the rows this arena last
  /// captured or restored (its lineage) and shares the rows before them.
  /// Attention rows are written at or past the position, so the lineage
  /// holds until the position moves below it: callers report that through
  /// ClipSnapshotLineage; Reset drops the lineage.
  void SetIncrementalSnapshots(bool enabled) noexcept {
    incremental_snapshots_ = enabled;
  }
  [[nodiscard]] bool IncrementalSnapshots() const noexcept {
    return incremental_snapshots_;
  }
  /// A restore whose attention rows this arena still holds copies only the
  /// recurrent, ring and conv state (on unless SUPERROC_CACHE_RESTORE_SKIP=0).
  void SetRestoreSkip(bool enabled) noexcept { restore_skip_ = enabled; }
  [[nodiscard]] bool RestoreSkip() const noexcept { return restore_skip_; }
  /// The live attention rows at and past `rows` may be rewritten.
  void ClipSnapshotLineage(std::uint32_t rows) noexcept {
    const std::lock_guard lock(lineage_mutex_);
    kv_lineage_rows_ = std::min(kv_lineage_rows_, rows);
  }
  /// True when the live attention rows [0, snapshot.ValidContext()) are the
  /// snapshot's own rows (its segments are on this arena's lineage).
  [[nodiscard]] bool HoldsSnapshotRows(
      const QwenGpuSnapshot& snapshot) const noexcept;
  [[nodiscard]] QwenGpuScratchView GetScratchView(
      std::size_t batch_size = 1) noexcept;
  void SetTargetLayerCapture(std::span<const std::uint32_t> target_layer_ids);
  [[nodiscard]] std::span<const std::uint32_t> GetTargetLayerCapture()
      const noexcept {
    return target_layer_ids_;
  }
  [[nodiscard]] std::optional<std::size_t> GetTargetLayerCaptureIndex(
      std::uint32_t layer) const noexcept;

  // sq16: env-gated (SUPERROC_VERIFY_DEBUG=1) per-stage snapshots for
  // decode-vs-verify diagnosis. No-op when disabled.
  void SnapVerifyStage(const char* tag, std::uint32_t layer,
                       const float* device, std::size_t floats_per_row,
                       std::size_t rows);
  void ClearVerifyDebug();
  [[nodiscard]] const std::vector<detail::VerifyDebugStage>& GetVerifyDebug()
      const noexcept {
    return verify_debug_;
  }

private:
  /// SUPERROC_CACHE_CHECK=1: throws unless the live state equals `snapshot`.
  void CheckHeldRestore(const QwenGpuSnapshot& snapshot);
  /// Flint mirrored ring: copy the just-restored live piece [dst_row,
  /// dst_row + kept) of window `layer` (one K/V half `plane`, kv_heads rows
  /// of kept positions each) to its mirror slots in the same launch-free
  /// 2D copies. `destination` is d_kv_cache.
  void MirrorFlintRingPiece(std::uint8_t* destination, std::size_t plane,
                            std::uint32_t layer, std::size_t dst_row,
                            std::uint32_t kept, std::size_t bpp,
                            hipStream_t stream);
  /// The rows of a compact copy, which holds every layer linearly, go to
  /// their places in the ring and its mirror.
  void RestoreFlintRingRows(const std::uint8_t* k_rows,
                            const std::uint8_t* v_rows,
                            std::uint32_t valid_context);
  /// The FP16 and the 8-bit copies of the restored FP32 rows of a ring.
  void CastFlintRingRows(std::uint32_t valid_context);
  void QuantFlintRingRows(std::uint32_t valid_context);
  /// A light copy may extend another light copy at an earlier boundary.
  [[nodiscard]] std::shared_ptr<const QwenGpuKvSegment> LineagePrefix(
      std::uint32_t valid_context, std::uint32_t* begin) const;
  /// The segment a new snapshot at `valid_context` extends, with the row it
  /// starts at; null for a full copy.
  [[nodiscard]] std::shared_ptr<const QwenGpuKvSegment> SnapshotBase(
      std::uint32_t valid_context, std::uint32_t* begin) const;
  void FreeAll() noexcept;
  void InitCompactKvGeometry();
  void AllocateRecurrentSnapshot();
  void SyncLivePointers() noexcept;
  [[nodiscard]] bool AllocateSsmReplayLog();

  core::ModelConfig config_;
  std::uint32_t max_context_;
  std::uint32_t max_batch_;
  QwenExecutionPolicy policy_;
  std::array<std::uint32_t, 128> glimmer_layer_rows_{};
  std::array<std::size_t, 128> glimmer_layer_base_{};
  std::size_t compact_kv_plane_elements_{0};
  // Flint mirrored ring half R (0 = linear). When set, the per-layer arrays
  // above hold the ring geometry (2R rows per window layer).
  std::uint32_t flint_ring_half_{0};
  models::inkling2::KvGeometry inkling_kv_{};
  std::uint32_t inkling_window_{0};
  std::vector<std::uint32_t> target_layer_ids_;
  bool incremental_snapshots_{false};
  bool restore_skip_{false};
  // The last snapshot segment this arena captured or restored and how many
  // of its leading rows the live attention rows still equal.
  // Cache lookups can check the rows while a request owns this arena.
  mutable std::mutex lineage_mutex_;
  void SetSnapshotLineage(std::weak_ptr<const QwenGpuKvSegment> segment,
                          std::uint32_t rows) noexcept {
    const std::lock_guard lock(lineage_mutex_);
    kv_lineage_ = std::move(segment);
    kv_lineage_rows_ = rows;
  }
  std::weak_ptr<const QwenGpuKvSegment> kv_lineage_;
  std::uint32_t kv_lineage_rows_{0};
  // Where the last restore that copied the window layers' rows put them: it
  // cleared the rows before those windows. 0: every row is there.
  std::uint32_t window_rows_restored_at_{0};
  // Persistent WMMA packed-KV workspace: rows per KV head, and the packed
  // prefix rows per full-attention layer the launcher has validated.
  std::uint32_t wmma_packed_rows_{0};
  std::vector<std::uint32_t> wmma_packed_through_;
  // Buffer 0 comes from the constructor; buffer 1 is allocated by the first
  // SaveState. `live_recurrent_` holds the current state, `saved_recurrent_`
  // the pinned one (meaningful while has_saved_state_), `source_recurrent_`
  // the buffer the most recent pass read.
  std::array<float*, 2> d_ssm_conv_buffers_{};
  std::array<void*, 2> d_ssm_deltanet_buffers_{};
  std::uint8_t live_recurrent_{0};
  std::uint8_t saved_recurrent_{0};
  std::uint8_t source_recurrent_{0};
  // Rows that only the logs have, see BeginRecurrentLogPass.
  struct RecurrentLog {
    struct Free {
      void operator()(void* buffer) const noexcept { (void)hipFree(buffer); }
    };
    std::unique_ptr<float, Free> learned;
    std::unique_ptr<RecurrentPlace, Free> on_gpu;
    // Where the states of the two buffers stand. Nothing: they lack no row.
    std::array<std::optional<RecurrentPlace>, 2> at;
    std::uint32_t position{0};  // of the next row of the live state
    // The rows of logged passes since SaveState.
    std::uint32_t begin{0};
    std::uint32_t end{0};
    bool last{false};  // the last pass was one
  };
  [[nodiscard]] bool RecurrentStateLags() const noexcept;
  void SettleRecurrentBuffers(std::uint8_t buffers, std::uint32_t position,
                              hipStream_t stream);
  void MoveOffPinnedState(hipStream_t stream);
  RecurrentLog recurrent_log_;
  float* d_ssm_replay_qkv_{nullptr};
  float* d_ssm_replay_alpha_{nullptr};
  float* d_ssm_replay_beta_{nullptr};
  std::uint32_t* d_ssm_replay_enabled_{nullptr};
  std::uint32_t saved_context_{0};
  // Mirror freshness: leading rows of d_glimmer_kv_f16 that match the
  // fp32 cache. Casts advance it; a rollback (RestoreState) clamps it to the
  // saved position so rewritten rows are re-cast.
  std::uint32_t glimmer_kv_f16_valid_rows_{0};
  std::uint32_t replay_last_position_{0};
  std::size_t replay_captured_positions_{0};
  bool has_saved_state_{false};
  bool replay_capture_active_{false};
  std::vector<detail::VerifyDebugStage> verify_debug_;
  std::size_t verify_debug_bytes_{0};
};

namespace detail {

/// Decode steps on this arena stop before the output head while this lives.
struct DeferOutputHead {
  DeferOutputHead(QwenGpuArena& owner, bool defer) : arena(owner) {
    arena.defer_output_head = defer;
  }
  ~DeferOutputHead() { arena.defer_output_head = false; }
  DeferOutputHead(const DeferOutputHead&) = delete;
  DeferOutputHead& operator=(const DeferOutputHead&) = delete;
  QwenGpuArena& arena;
};

}  // namespace detail

/// Load-time FP4 slot attach for one executor stream. Attaches
/// `stream` (reusing a free set, else growing the table, configured or not)
/// and warms the set's buffers; a no-op for models without ROCmFP4 tensors.
/// Called from the executor constructor, never in-step.
void AttachAndWarmRocmFp4ExecutorSet(hipStream_t stream,
                                     const models::QwenModelWeights& weights,
                                     const core::ModelConfig& config);

/// Which parts of a mixture-of-experts model a long prompt runs in F16:
/// "f16-experts-v1", "f16-mixers-v1", "f16-experts-mixers-v1", or empty for
/// none. The state such a pass leaves is rounded differently, so a saved
/// conversation carries this as part of its identity.
[[nodiscard]] std::string MoeF16PromptRoute(
    const models::QwenModelWeights& weights);
/// The fewest rows of a prompt pass that takes that route; zero without one.
[[nodiscard]] std::size_t MoeF16PromptMinRows(
    const models::QwenModelWeights& weights);

/// The same two for LFM2 files: which kernels their prompt passes run, and the
/// fewest rows of a pass that runs them.
[[nodiscard]] std::string Lfm2PromptRoute(
    const models::QwenModelWeights& weights);
[[nodiscard]] std::size_t Lfm2PromptMinRows(
    const models::QwenModelWeights& weights);
/// Whether an LFM2 file runs its routed experts in F16.
[[nodiscard]] bool Lfm2PromptExpertsOnF16(
    const models::QwenModelWeights& weights);

/// A line for the log when the F16 prompt kernels are asked for and an LFM2
/// file has blocks that cannot use them because their weights have mixed
/// types; else empty.
[[nodiscard]] std::string Lfm2F16DenseNote(
    const models::QwenModelWeights& weights);

/// End-to-end GPU model executor running directly on the gfx1151 RDNA 3.5 CUs.
class QwenGpuExecutor {
public:
  explicit QwenGpuExecutor(
      std::shared_ptr<const QwenGpuModel> model,
      std::uint32_t max_context = 4096,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production());
  ~QwenGpuExecutor();

  [[nodiscard]] static std::unique_ptr<QwenGpuExecutor> Create(
      std::shared_ptr<const QwenGpuModel> model,
      std::string* error_msg = nullptr, std::uint32_t max_context = 4096,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production());

  [[nodiscard]] static std::unique_ptr<QwenGpuExecutor> CreateFromGguf(
      std::shared_ptr<const core::GgufReader> reader,
      std::string* error_msg = nullptr, std::uint32_t max_context = 4096,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production(),
      unsigned cpu_layers = 0);

  /// Generates tokens auto-regressively on GPU with streaming callback.
  std::vector<tokenization::TokenId> Generate(
      std::span<const tokenization::TokenId> prompt_tokens,
      const models::GenerationOptions& options,
      const std::function<bool(tokenization::TokenId, std::string_view)>&
          on_token = nullptr);

  /// Continues generation from an exact retained prompt prefix.
  ///
  /// The executor state must represent prompt_tokens[0:cached_prefix_tokens].
  /// A zero prefix is a cold prefill over the complete prompt.
  std::vector<tokenization::TokenId> GenerateFromPrefix(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::size_t cached_prefix_tokens,
      const models::GenerationOptions& options,
      const std::function<bool(tokenization::TokenId, std::string_view)>&
          on_token = nullptr);

  [[nodiscard]] const core::ModelConfig& GetConfig() const noexcept {
    return weights_.config;
  }

  // LLAMA: llama executors carry no Qwen tokenizer; fail loudly
  // instead of dereferencing null.
  [[nodiscard]] const tokenization::QwenTokenizer& GetTokenizer() const {
    if (tokenizer_ == nullptr) {
      throw std::logic_error(
          "llama model has no Qwen tokenizer; use "
          "GetModel().GetLlamaTokenizer()");
    }
    return *tokenizer_;
  }

  [[nodiscard]] const QwenGpuModel& GetModel() const noexcept {
    return *model_;
  }

  [[nodiscard]] const std::shared_ptr<const QwenGpuModel>& GetSharedModel()
      const noexcept {
    return model_;
  }

  [[nodiscard]] const QwenExecutionPolicy& GetExecutionPolicy() const noexcept {
    return policy_;
  }

  /// Runs one single token forward step on GPU, returning next token ID.
  [[nodiscard]] tokenization::TokenId ForwardToken(
      tokenization::TokenId token_id, std::uint32_t pos,
      bool compute_logits = true);

  /// Advances two to eight independent retained sessions in one
  /// layer-synchronous decode step. Stateless projections share weight reads;
  /// every row still addresses its own KV cache and recurrent state.
  [[nodiscard]] static std::vector<tokenization::TokenId> ForwardTokenBatch(
      std::span<const QwenGpuBatchItem> items);

  /// Advances two to eight independent Inkling 2 sessions in one cross-session
  /// rows pass (SUPERROC_INK_BATCH_SESSIONS=1): each item's next token runs
  /// against that session's own KV / conv state at its own position, all rows
  /// through the same per-visit arithmetic as ExecuteInkling2DecodeRows. The
  /// coordinator (items.front()) owns the pass; the others' streams must be
  /// idle. Each session's softcapped logits and argmax land in its own
  /// GetInkling2Scratch() so a batched step leaves every session exactly as a
  /// serial step would. Returns each session's greedy argmax.
  [[nodiscard]] static std::vector<tokenization::TokenId>
  ForwardInkling2DecodeRowsBatch(std::span<const QwenGpuBatchItem> items);

  /// Flint (SUPERROC_FLINT_BATCH_SESSIONS=1): two to eight independent flint
  /// sessions advanced in one cross-session rows pass. Each item's next token
  /// runs against that session's own KV planes at its own position, through
  /// the exact per-token decode arithmetic; the stateless projections share
  /// one weight read across rows. The coordinator (items.front()) owns the
  /// pass; the others' streams must be idle. Every session's logits land in
  /// its own decode scratch and its argmax in .sampled_token. Returns each
  /// session's greedy argmax.
  [[nodiscard]] static std::vector<tokenization::TokenId>
  ForwardFlintDecodeRowsBatch(std::span<const QwenGpuBatchItem> items);

  /// Runs batched prompt prefill on GPU, returning the first predicted token
  /// ID.
  [[nodiscard]] tokenization::TokenId ForwardPromptBatch(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos = 0, bool compute_logits = true);

  /// Verifies a chunk of speculative draft candidate tokens in a single
  /// parallel prefill forward pass on the GPU.
  [[nodiscard]] std::vector<tokenization::TokenId> ForwardVerificationChunk(
      std::span<const tokenization::TokenId> candidate_tokens,
      std::uint32_t start_pos, bool capture_logits = false);
  /// Rows the target verifies in one chunk, see VerificationRows. The
  /// inkling2 verify pass takes up to 64 rows, and rows above 8 run the prompt
  /// pass, not the decode-rows pass plain serving uses: borderline argmaxes can
  /// differ in the last bits. Its loss over 4,088 tokens is that of the prompt
  /// pass to the last digit, and that of the decode rows within the noise. A
  /// dense Qwen3.5-type model with a weight format that has no half-precision
  /// product keeps the short check.
  [[nodiscard]] std::uint32_t MaxVerificationRows() const noexcept {
    const std::uint32_t rows = VerificationRows(weights_.config);
    return ShortChecksOnly() ? std::min(rows, kQwenVerifyRows) : rows;
  }
  [[nodiscard]] speculative::WideCheck WideCheckCost() const noexcept {
    if (ShortChecksOnly())
      return {.cost = 1.2};
    return hip::WideCheckCost(weights_.config);
  }
  /// Whether a chunk of that size is one pass. Otherwise its rows run one
  /// after another, and a rejected row costs a whole token's time.
  [[nodiscard]] bool VerifiesRowsInOnePass() const noexcept;
  /// Shares exact projections across independent speculative chunks. Each
  /// sequence retains its own causal attention, recurrence and replay state.
  [[nodiscard]] static std::vector<std::vector<tokenization::TokenId>>
  ForwardVerificationBatch(std::span<const QwenGpuVerificationItem> items);
  void CommitVerificationChunk(
      std::span<const tokenization::TokenId> committed_tokens,
      std::uint32_t start_pos);
  // Muse Glimmer ring layers: restore the sliding-window slots overwritten by
  // rejected verification rows from the copy taken before the verify
  // forward's ring writes. A no-op when no verify backup is pending.
  void RestoreGlimmerRingVerificationBackup(
      std::size_t committed_count, std::uint32_t verification_start_pos);
  /// Gives up the last verification pass from `start_pos` on, the rows that
  /// were kept included, once RestoreState has run: what a cancelled request
  /// leaves behind must be the state before that pass.
  void AbandonVerification(std::uint32_t start_pos);
  [[nodiscard]] std::span<const float> GetVerificationHiddenStates()
      const noexcept {
    return h_verification_hidden_;
  }
  // Device copy of the verification tap rows ([row][tap][hidden] F32) when
  // the rows pass ran the device-tap path; null on today's host path. Valid
  // until the next verification pass overwrites it.
  [[nodiscard]] const float* GetVerificationHiddenDevice() const noexcept {
    return last_verify_hidden_device_ ? d_inkling_verify_taps_ : nullptr;
  }
  // Row width (tap_count * hidden) of the last verification capture, host
  // or device path alike. Zero when nothing was captured.
  [[nodiscard]] std::size_t GetVerificationHiddenWidth() const noexcept {
    return last_verify_hidden_width_;
  }
  [[nodiscard]] std::span<const float> GetVerificationLogits() const noexcept {
    return h_verification_logits_;
  }
  [[nodiscard]] std::span<const float> CopyVerificationLogits(std::size_t row);

  /// Announces that the tokens after the next passes are chosen by a sampler
  /// with this SamplerState::PartialLogitSlack: with a two-stage head the
  /// passes then compute only the top of each row. Nothing (the default) asks
  /// for whole rows. Every reader below still answers for the whole row: one
  /// that needs more than the top computes it first.
  void SetHeadSlack(std::optional<float> slack) noexcept {
    head_slack_ = slack;
  }
  [[nodiscard]] bool HasTwoStageHead() const noexcept {
    return two_stage_ != nullptr;
  }
  /// What the output head read for the last row, or for one row of the last
  /// verification pass, when only the top of that row was computed; empty when
  /// the whole row is there. LogitsFromHeadInput gives the row for it, any
  /// time later.
  [[nodiscard]] std::span<const float> LastHeadInput() const;
  [[nodiscard]] std::span<const float> VerificationHeadInput(
      std::size_t row) const;
  [[nodiscard]] std::vector<float> LogitsFromHeadInput(
      std::span<const float> input) const;

  /// Copies the logits produced by the most recent forward pass to host memory.
  [[nodiscard]] std::span<const float> CopyLastLogits();
  // INKLING2: the SUPERROC_INK_DUMP sums of the last prompt (three per slot:
  // attention output, FFN output, layer output; then result_norm and
  // result_output). Empty unless dumping is enabled.
  [[nodiscard]] std::vector<float> CopyInkling2Dump() const;
  // INKLING2: the unpadded logits of the last forward pass, for the greedy
  // gate's per-step top-5 comparison against the reference pack.
  [[nodiscard]] std::vector<float> CopyInkling2Logits() const;
  // One prompt chunk (n <= 2048) through Inkling2PromptPass with
  // want_all_logits; returns n x vocab host logits. Test/support path for
  // the prompt-pass PPL; leaves the cache as the prompt pass leaves it.
  [[nodiscard]] std::vector<float> ForwardInkling2PromptAllLogits(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos = 0);
  // Per-slot hidden trace of one prompt: the prompt-pass last
  // row per slot, or the token-by-token decode final token per slot.
  // Returns slots*hidden host floats. Test/support path; leaves the cache
  // as the traced pass leaves it.
  [[nodiscard]] std::vector<float> CaptureInkling2SlotTracePrompt(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos = 0);
  [[nodiscard]] std::vector<float> CaptureInkling2SlotTraceDecode(
      std::span<const tokenization::TokenId> prompt_tokens);
  // Per-op dump of one walk slot (see inkling2_decode.hpp for
  // the stage layout): prompt-pass last row vs token-by-token decode final
  // token. Returns stages*stage_dim host floats; stage_dim_out receives the
  // stage pitch. Test/support path; leaves the cache as the pass leaves it.
  [[nodiscard]] std::vector<float> CaptureInkling2OpDumpPrompt(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos, std::uint32_t slot,
      std::uint32_t* stage_dim_out);
  [[nodiscard]] std::vector<float> CaptureInkling2OpDumpDecode(
      std::span<const tokenization::TokenId> prompt_tokens, std::uint32_t slot,
      std::uint32_t* stage_dim_out);
  // hipEvent time per op group of one Inkling2PromptPass.
  // Test/support path; leaves the cache as the pass leaves it.
  [[nodiscard]] Inkling2PromptProfile ProfileInkling2PromptPass(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos = 0);

  /// Final-norm logits for one row still resident from the last
  /// muse-glimmer prefill chunk. Does not change the KV cache.
  void MaterializeGlimmerRowLogits(std::size_t row);
  // LFM2: final-norm logits for one row still resident from the last
  // LFM2 batched prefill chunk. Does not change the KV cache.
  void MaterializeLfm2RowLogits(std::size_t row);
  // LFM2: how many ForwardLfm2PromptBatch passes took the short-split
  // attention form on this executor. The perplexity tool reads it to show
  // its short passes really engaged the switch.
  [[nodiscard]] std::uint64_t Lfm2ShortSplitPasses() const noexcept {
    return lfm2_short_split_passes_;
  }
  void MaterializeFlintRowLogits(std::size_t row);
  /// The row form of the family that ran the last prompt pass.
  void MaterializePromptRowLogits(std::size_t row);

  /// Samples the most recent device-resident logit row and transfers one token.
  [[nodiscard]] tokenization::TokenId SampleLastLogits(
      sampling::SamplerState& sampler);

  /// Restores a saved frontier row and samples with the same GPU operations
  /// as a fresh autoregressive request.
  [[nodiscard]] tokenization::TokenId SampleCachedLogits(
      std::span<const float> logits, sampling::SamplerState& sampler);

  /// Samples one row from the most recent verification batch without copying
  /// its vocabulary-sized logits to the host.
  [[nodiscard]] tokenization::TokenId SampleVerificationLogits(
      std::size_t row, sampling::SamplerState& sampler);

  /// Performs one exact sampled-speculation accept/residual decision on the
  /// GPU, returning only the decision and selected token.
  [[nodiscard]] QwenSampledVerificationResult VerifySampledToken(
      std::size_t row, tokenization::TokenId draft_token,
      std::span<const tokenization::TokenId> draft_candidate_ids,
      std::span<const float> draft_candidate_probabilities,
      double draft_token_probability, sampling::SamplerState& sampler);

  /// Enables host capture of every final-layer prompt hidden state. Disabled
  /// by default so ordinary prefill does not incur device-to-host copies.
  /// `first_row` lets a caller that only consumes a tail of the prompt (the
  /// drafter prime) skip the leading rows' device-to-host copies; the rows
  /// that are copied keep their absolute offsets.
  void SetPromptHiddenCapture(
      bool enabled, std::span<const std::uint32_t> target_layer_ids = {},
      std::uint32_t first_row = 0);

  /// The host memory in which the widest prompt pass hands its rows to a
  /// drafter that reads `layers` layers of the target.
  [[nodiscard]] static std::size_t PromptHiddenBytes(
      const core::ModelConfig& config, std::uint32_t max_context,
      const QwenExecutionPolicy& policy, std::size_t layers);
  /// Takes that memory and the one for the logits of a checked draft now, so
  /// that no request has to ask for them when the memory is full. False: they
  /// do not fit; a request asks again.
  [[nodiscard]] bool ReserveDraftMemory(std::size_t layers);
  /// The same for what a check of drafts or of text a grammar fixes writes: the
  /// log and the logits of its rows.
  [[nodiscard]] bool ReserveCheckMemory();

  /// Returns the flattened [prompt_tokens, hidden_size] capture from the most
  /// recent ForwardPromptBatch call.
  [[nodiscard]] std::span<const float> GetPromptHiddenStates() const noexcept {
    return h_prompt_hidden_.empty()
               ? std::span<const float>{}
               : std::span<const float>(h_prompt_hidden_.data(),
                                        h_prompt_hidden_.size());
  }

  /// Copies the final-layer hidden state from the most recent forward pass.
  [[nodiscard]] std::span<const float> CopyLastHidden();
  /// One decoded input row after the final RMS norm, without layer taps.
  [[nodiscard]] std::span<const float> CopyLastNormalizedHidden();

  // sq16: env-gated (SUPERROC_VERIFY_DEBUG=1) per-stage snapshots from the most
  // recent decode or verification forward on this session's arena.
  void ClearVerifyDebug();
  [[nodiscard]] const std::vector<detail::VerifyDebugStage>& GetVerifyDebug()
      const noexcept;

  [[nodiscard]] std::uint32_t GetMaxPromptBatch() const noexcept {
    return arena_.GetMaxBatch();
  }
  /// Rows of a pass that is not the last one of its prompt.
  [[nodiscard]] std::uint32_t GetPromptPassRows() const noexcept {
    return weights_.config.inkling2
               ? arena_.GetMaxBatch()
               : std::min(arena_.GetMaxBatch(),
                          std::max(policy_.prompt_batch,
                                   QwenExecutionPolicy::kMinPromptBatch));
  }
  [[nodiscard]] std::uint32_t GetMaxContext() const noexcept {
    return arena_.GetMaxContext();
  }
  /// The session stream that owns this executor's slot set.
  /// A drafter backend created for this session aliases its own stream here.
  [[nodiscard]] hipStream_t ArenaStream() const noexcept {
    return arena_.stream;
  }
  [[nodiscard]] static QwenGpuMemoryUsage EstimateMemoryUsage(
      const core::ModelConfig& config, std::uint32_t max_context,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production());
  [[nodiscard]] QwenGpuMemoryUsage GetMemoryUsage() const;
  // Part of the above: the NPU's copy of the weights.
  [[nodiscard]] std::size_t NpuWeightCopyBytes() const noexcept;
  void SetCancellationCheck(std::function<bool()> check) {
    cancellation_check_ = std::move(check);
    vision_input_.SetCancellationCheck(cancellation_check_);
    glimmer_vision_input_.SetCancellationCheck(cancellation_check_);
  }
  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      std::uint32_t valid_context) const;
  [[nodiscard]] std::optional<std::size_t> LightSnapshotPayloadBytes(
      std::uint32_t valid_context) const;
  void ConfigureVision(
      std::shared_ptr<const models::qwen::vision::Prompt> prompt,
      std::shared_ptr<models::qwen::vision::Encoder> encoder);
  /// Muse-Glimmer images of the next request: the prompt's placeholder runs
  /// and the projector that fills them (both empty for a text request).
  void ConfigureGlimmerVision(
      std::shared_ptr<const models::glimmer::vision::Prompt> prompt,
      std::shared_ptr<models::glimmer::vision::Encoder> encoder);
  /// Device row of `hidden` floats for the next Inkling 2 step. Null is the
  /// token lookup. The step that consumes it clears the pointer.
  void SetInklingStepRow(const float* device_row) noexcept {
    inkling_step_row_ = device_row;
  }
  /// Device rows `[count][hidden]` (F32) for the next Inkling prefill.
  /// `positions` are absolute prompt positions, ascending, one per row. That
  /// prefill consumes the pair and clears it. A position outside the call's
  /// `[start_pos, start_pos + n)` throws. Empty `positions` clears a previous
  /// set. Do not combine with SetInklingStepRow on the same call.
  void SetInklingPromptRows(const float* device_rows,
                            std::vector<std::uint32_t> positions) {
    if (positions.empty() || device_rows == nullptr) {
      inkling_prompt_rows_ = nullptr;
      inkling_prompt_positions_.clear();
      if (!positions.empty()) {
        throw std::runtime_error("inkling2 prompt rows need a device pointer");
      }
      return;
    }
    inkling_prompt_rows_ = device_rows;
    inkling_prompt_positions_ = std::move(positions);
  }
  /// The absolute prompt positions of the current request that hold image
  /// rows, ascending. While the set is non-empty, an Inkling prompt pass or
  /// decode step over one of these positions that was not handed its image
  /// row throws instead of embedding the placeholder token. Empty clears it.
  void SetInklingImagePositions(std::vector<std::uint32_t> positions) {
    inkling_image_positions_ = std::move(positions);
  }
  [[nodiscard]] models::qwen::vision::DeviceInput& VisionInput() noexcept {
    return vision_input_;
  }
  [[nodiscard]] const models::qwen::vision::RopeLayout& VisionLayout()
      const noexcept {
    return vision_input_.layout();
  }
  [[nodiscard]] std::unique_ptr<QwenGpuSnapshot> SaveSnapshot(
      std::uint32_t valid_context, bool resident = false);
  /// A prompt checkpoint inside one pass, for LFM2 and Inkling 2: the next
  /// chunk holding `position`
  /// also leaves the recurrent state and the logits of that row, which
  /// SavePromptCheckpoint and the two accessors below hand over.
  [[nodiscard]] bool CanCheckpointPromptInPass() const noexcept;
  /// The buffers for that state, kept from then on. False without the memory
  /// for them.
  [[nodiscard]] bool ReservePromptCheckpoint();
  void ArmPromptCheckpoint(std::uint32_t position);
  void DisarmPromptCheckpoint() noexcept { prompt_checkpoint_position_ = 0; }
  [[nodiscard]] std::unique_ptr<QwenGpuSnapshot> SavePromptCheckpoint();
  [[nodiscard]] tokenization::TokenId PromptCheckpointFrontier()
      const noexcept {
    return prompt_checkpoint_frontier_;
  }
  [[nodiscard]] std::vector<float> TakePromptCheckpointLogits() noexcept {
    return std::move(h_prompt_checkpoint_logits_);
  }
  /// Whether the prompt pass that ran over [begin, end), and nothing after it,
  /// still holds the state of a prompt that ends at `position`: its attention
  /// rows are where they were written, and the last layer's output rows are in
  /// place until the next pass. A running state is kept for the armed rows.
  [[nodiscard]] bool PromptPassHolds(std::uint32_t begin, std::uint32_t end,
                                     std::uint32_t position) const noexcept;
  /// Saved rows inside a prompt pass. Before it: the positions, ascending and
  /// strictly inside it, whose state it has to keep. False without the memory
  /// for that; then none of them can be saved. DropPromptRows lets go of what
  /// the pass kept.
  [[nodiscard]] bool ArmPromptRows(std::span<const std::uint32_t> positions);
  void DropPromptRows() noexcept;
  /// After the pass, which began at `begin`: SaveSnapshot and the last logits
  /// become those of a prompt that ends at the armed `position`.
  /// LeavePromptRows goes back to the end of the pass, `rows` tokens long.
  void StandAtPromptRow(std::uint32_t begin, std::uint32_t position);
  void LeavePromptRows(std::size_t rows);
  /// Rows of the first piece of the prompt pass that ran last; 0 when it ran
  /// on its own.
  [[nodiscard]] std::size_t LastPromptPairFirstRows() const noexcept {
    return prompt_pair_first_;
  }
  void RestoreSnapshot(const QwenGpuSnapshot& snapshot);
  void RestoreCompactSnapshot(std::span<const std::uint8_t> payload,
                              std::uint32_t expected_valid_context);
  /// The session's position moved to `rows`: attention rows from there on
  /// may be rewritten, so later snapshots copy them again.
  void ClipSnapshotLineage(std::uint32_t rows) noexcept {
    arena_.ClipSnapshotLineage(rows);
  }
  /// A restore of `snapshot` would find its attention rows already in place.
  [[nodiscard]] bool HoldsSnapshotRows(
      const QwenGpuSnapshot& snapshot) const noexcept {
    return arena_.RestoreSkip() && arena_.HoldsSnapshotRows(snapshot);
  }

  /// Resets GPU state. Any reset failure is retained and rethrown by the next
  /// fallible operation; invalidation/cleanup itself remains noexcept.
  void Reset() noexcept;
  void SaveState(std::uint32_t valid_context);
  void RestoreState();
  /// Ends replay capture after the last verification chunk.
  void FinishVerification();

private:
  void CheckPrefillCancellation() const;
  void PrefillLayerCheckpoint(std::uint32_t layer);
  /// Gives the NPU its part of the prompt pass (SUPERROC_NPU), or prints why
  /// the GPU does all of it.
  void PrepareNpu();
  std::function<bool()> cancellation_check_;
  std::array<hipEvent_t, 2> prefill_events_{};
  void CheckReset() const {
    if (reset_failure_)
      std::rethrow_exception(reset_failure_);
  }
  std::exception_ptr reset_failure_;
  void ReplaySsmState(std::uint32_t position, std::uint32_t count = 1);
  /// Whether a pass of `rows` rows can leave the recurrent state behind its
  /// log. If not, brings the state up to date for a pass that writes it.
  [[nodiscard]] bool LogsRecurrence(std::uint32_t rows, hipStream_t stream);
  void EnsureVerificationLogits(std::size_t batch_size);
  /// Consecutive rows of a pass that belong to one session.
  struct HeadPart {
    QwenGpuExecutor* executor;
    std::size_t rows;
  };
  /// Runs the two-stage head on a pass's head inputs, when there is one and
  /// every session announced a slack, and waits for it. True: `tokens` holds
  /// each row's best token and the sessions keep the tops, as their
  /// verification rows or as their last row. False: nothing happened that
  /// counts, run the whole head.
  static bool RunTwoStageHead(
      std::span<const HeadPart> parts, bool verify, const float* inputs,
      std::span<tokenization::TokenId> tokens, hipStream_t stream,
      std::size_t longest = detail::QwenTwoStageHead::kMaxRows);
  [[nodiscard]] bool WantsTwoStageHead() const noexcept;
  /// Where the last row's whole logits belong.
  [[nodiscard]] float* LastLogits();
  /// Passes compute whole rows while this lives (when `whole`).
  struct WholeRows {
    WholeRows(QwenGpuExecutor& owner, bool whole)
        : executor(owner), slack(owner.head_slack_) {
      if (whole)
        executor.head_slack_.reset();
    }
    ~WholeRows() { executor.head_slack_ = slack; }
    WholeRows(const WholeRows&) = delete;
    WholeRows& operator=(const WholeRows&) = delete;
    QwenGpuExecutor& executor;
    std::optional<float> slack;
  };
  /// The token `sampler` draws from the kept top of a row; nothing when that
  /// does not decide it.
  std::optional<tokenization::TokenId> SampleKeptRow(
      const detail::KeptHeadRows& kept, std::size_t row,
      sampling::SamplerState& sampler);
  /// Computes a row whole of which only the top was.
  void CompleteLastRow();
  void CompleteVerificationRow(std::size_t row);
  void PrepareInt4Route();
  [[nodiscard]] GpuSamplingParameters PrepareGpuSamplingParameters(
      const sampling::SamplerState& sampler);

  [[nodiscard]] tokenization::TokenId ForwardPromptChunk(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos, bool compute_logits);
  // Output norm and LM head of one row of the pass that ran last: `values` is
  // the row PromptPassRowDevice handed over.
  void LaunchPromptRowHead(const float* values);
  /// Device values of `row` of the prompt pass that ran last. A pair keeps the
  /// first piece's rows in a buffer of their own, so the half the row lies in
  /// decides where they are. Throws past the pass's rows instead of reading
  /// there.
  [[nodiscard]] const float* PromptPassRowDevice(std::size_t row) const;
  [[nodiscard]] bool ArmRecurrentRows(std::span<const std::uint32_t> positions);
  /// The dense and expert Qwen stack over one piece of the prompt.
  [[nodiscard]] detail::PromptPass QwenPromptPass(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos, bool compute_logits, std::optional<int> half);
  /// Reads how the NPU runs of a prompt pass ended; throws when one failed.
  void EndNpuPass(std::size_t rows);
  /// Rows of the first of two pieces that run as a pair at the head of `rows`
  /// prompt rows; 0 when the next piece runs on its own.
  [[nodiscard]] std::size_t PairedFirstRows(std::size_t rows,
                                            std::uint32_t start_pos);
  [[nodiscard]] tokenization::TokenId ForwardPromptPair(
      std::span<const tokenization::TokenId> prompt_tokens, std::size_t first,
      std::uint32_t start_pos, bool compute_logits);
  /// Leaves a pair's rows where one pass leaves them when a reader will ask
  /// for them (rows armed): the second piece's rows move over the first
  /// piece's place, and the first piece's rows are copied in front of them.
  /// `rows_in_pass` is the arena's own rows, where the second piece's rows
  /// are. Records the split either way, so a reader asks for a row through
  /// PromptPassRowDevice.
  void LayPairRows(float* rows_in_pass, std::size_t first, std::size_t rows);
  // GLIMMER: attention-only prefill. Dequant-BF16 GEMM, tiled SWA attention.
  [[nodiscard]] tokenization::TokenId ForwardGlimmerPromptChunk(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos, bool compute_logits);
  /// The Glimmer stack over one piece of the prompt; `half` as in
  /// QwenPromptPass. A paired pass stops before and after its feed-forward
  /// block and again after it, so the pair driver can order the two halves.
  [[nodiscard]] detail::PromptPass GlimmerPromptPass(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos, bool compute_logits, std::optional<int> half);
  /// How many of the next `rows` one Glimmer pass takes: with the NPU, the
  /// whole pairs in front, so that a few rows more do not cost the pair. The
  /// rest follows in a pass of its own. `rows` where there is no pair.
  [[nodiscard]] std::size_t GlimmerPairableRows(std::size_t rows,
                                                std::uint32_t start_pos);
  /// Rows of the first of two Glimmer pieces that run as a pair at the head
  /// of `rows` prompt rows; 0 when the piece runs on its own.
  [[nodiscard]] std::size_t GlimmerPairedFirstRows(std::size_t rows,
                                                   std::uint32_t start_pos);
  [[nodiscard]] tokenization::TokenId ForwardGlimmerPromptPair(
      std::span<const tokenization::TokenId> prompt_tokens, std::size_t first,
      std::uint32_t start_pos, bool compute_logits);
  // LFM2: single-token loop over ExecuteLfm2DecodeStep (batched prefill later).
  [[nodiscard]] tokenization::TokenId ForwardLfm2PromptChunk(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos, bool compute_logits);
  // LFM2: batched prefill for lfm2moe (batch >= 2).
  [[nodiscard]] tokenization::TokenId ForwardLfm2PromptBatch(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos, bool compute_logits);
  [[nodiscard]] tokenization::TokenId ForwardFlintPromptChunk(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos, bool compute_logits);
  // INKLING2: single-token loop over ExecuteInkling2DecodeStep, one forward
  // per token; each of the 48 slots keeps its own KV and conv state.
  [[nodiscard]] tokenization::TokenId ForwardInkling2PromptChunk(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos, bool compute_logits);
  [[nodiscard]] tokenization::TokenId ForwardLlamaPromptChunk(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos, bool compute_logits);
  [[nodiscard]] tokenization::TokenId ForwardLlamaPromptBatch(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos, bool compute_logits);
  // block verification for llama through its prefill path
  // (logits for every row, target-layer taps per row).
  [[nodiscard]] std::vector<tokenization::TokenId>
  ForwardLlamaVerificationChunk(
      std::span<const tokenization::TokenId> candidate_tokens,
      std::uint32_t start_pos, bool capture_logits);
  [[nodiscard]] tokenization::TokenId ForwardFlintPromptBatch(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos, bool compute_logits);
  [[nodiscard]] std::vector<tokenization::TokenId>
  ForwardDecodeEquivalentVerificationChunk(
      std::span<const tokenization::TokenId> candidate_tokens,
      std::uint32_t start_pos, bool capture_logits);
  // LFM2: rows 2..8 through the exact single-token decode arithmetic with
  // shared weight reads; CommitVerificationChunk restores the accepted
  // prefix's conv state from the per-row snapshots.
  [[nodiscard]] std::vector<tokenization::TokenId> ForwardLfm2VerificationRows(
      std::span<const tokenization::TokenId> tokens, std::uint32_t start_pos,
      bool capture_logits);
  // Flint: rows 2..8 through the exact single-token decode arithmetic with
  // shared weight reads; each row writes its KV at its final position, and
  // there is no recurrent state to roll back.
  // Muse Glimmer rows 2..8 through the exact single-token decode
  // arithmetic (ExecuteGlimmerDecodeStep ops): FP4 projections share weight
  // reads through superroc_fp4_gemv_verify_m; norms, rope, KV writes and
  // attention match decode row by row. Commit is bookkeeping only.
  [[nodiscard]] std::vector<tokenization::TokenId>
  ForwardGlimmerVerificationChunk(
      std::span<const tokenization::TokenId> candidate_tokens,
      std::uint32_t start_pos, bool capture_logits);
  // Muse Glimmer cross-session verification: the items' rows concatenated
  // into one rows pass on the coordinator (items.front()). Projections
  // share one weight read across all rows; rope, KV writes and attention
  // run per item against that session's own arena, KV plane and position.
  // Each item's result equals its single-session verification: KV at the
  // same positions, logits in its own verification scratch, hidden state
  // left where its own readers look.
  [[nodiscard]] static std::vector<std::vector<tokenization::TokenId>>
  ForwardGlimmerVerificationBatch(
      std::span<const QwenGpuVerificationItem> items);
  [[nodiscard]] std::vector<tokenization::TokenId> ForwardFlintVerificationRows(
      std::span<const tokenization::TokenId> tokens, std::uint32_t start_pos,
      bool capture_logits);
  // More than eight rows, which only a copy from the conversation asks for:
  // Flint's prompt pass, then the output head on every row. The prompt pass
  // reads each expert once for all rows; Flint keeps no state beside its KV.
  [[nodiscard]] std::vector<tokenization::TokenId> ForwardFlintCopiedRows(
      std::span<const tokenization::TokenId> tokens, std::uint32_t start_pos,
      bool capture_logits);
  // The output head of both: from the normed rows in the scratch to a token,
  // and logits where they are asked for, per row.
  [[nodiscard]] std::vector<tokenization::TokenId> FinishFlintRows(
      std::size_t rows, bool capture_logits);
  // Rows 2..64 through Inkling2PromptPass (want_all_logits into
  // the verification logits, per-row conv histories into d_inkling_row_conv_);
  // CommitVerificationChunk restores the accepted prefix's conv state from
  // the per-row snapshots. Predictions are the per-row argmaxes, the same
  // rule ForwardDecodeEquivalentVerificationChunk applies.
  [[nodiscard]] std::vector<tokenization::TokenId>
  ForwardInkling2VerificationRows(std::span<const tokenization::TokenId> tokens,
                                  std::uint32_t start_pos, bool capture_logits);
  // A long check needs a half-precision product for each large one.
  [[nodiscard]] bool ShortChecksOnly() const noexcept {
    return VerifyHalfBytes(weights_.config) != 0 &&
           !HalfVerifyProductsSupported(weights_);
  }

  std::shared_ptr<const QwenGpuModel> model_;
  const models::QwenModelWeights& weights_;
  const tokenization::QwenTokenizer* tokenizer_;
  const QwenExecutionPolicy policy_;
  QwenGpuArena arena_;
  std::shared_ptr<class CpuPrefix> cpu_prefix_;
  const detail::HipGraphCaptureKey graph_key_;
  // Four decode-graph executors (full-layer splits 16/32/64/128,
  // index = log2(splits) - 4). Non-AUTO paths use [0] exactly as the old
  // single executor; Flint+split-K+AUTO with SUPERROC_FLINT_GRAPH_AUTO=1
  // uses one per split class.
  std::array<detail::HipGraphDecodeExecutor, 4> graph_executors_;
  models::qwen::vision::DeviceInput vision_input_;
  models::glimmer::vision::DeviceInput glimmer_vision_input_;
  // Inkling 2: one optional image row for the next decode step. Null keeps
  // the token lookup. Cleared when that step starts.
  const float* inkling_step_row_{nullptr};
  // Inkling 2: optional image rows for the next prefill. Device pointer is
  // [count][hidden] F32; positions are absolute and ascending. Cleared when
  // that prefill starts.
  const float* inkling_prompt_rows_{nullptr};
  std::vector<std::uint32_t> inkling_prompt_positions_;
  std::vector<std::uint32_t> inkling_image_positions_;
  std::vector<float> h_logits_;
  PinnedHostBuffer h_prompt_hidden_;
  std::uint32_t prompt_checkpoint_position_{0};
  tokenization::TokenId prompt_checkpoint_frontier_{0};
  std::vector<float> h_prompt_checkpoint_logits_;
  struct HipFreeDeleter {
    void operator()(void* p) const noexcept { (void)hipFree(p); }
  };
  // A pair of prompt pieces: the hidden rows of the first, then the input of
  // each piece's feed-forward block.
  std::array<std::unique_ptr<void, HipFreeDeleter>, 3> d_pair_rows_;
  // A pair of Glimmer pieces: the first piece's hidden rows and its
  // half-precision activation scratch; the second piece uses the arena's.
  std::array<std::unique_ptr<void, HipFreeDeleter>, 2> d_glimmer_pair_rows_;
  std::unique_ptr<void, HipFreeDeleter> d_prompt_checkpoint_conv_;
  // INKLING2 prompt checkpoint (armed position): the local slots' full rings
  // (K block then V block) and the per-slot conv state. Captured mid-pass by
  // ForwardInkling2PromptChunk when the walk reaches the armed position;
  // consumed by SavePromptCheckpoint. Full-slot rows are positional and are
  // read straight from the live cache.
  std::unique_ptr<void, HipFreeDeleter> d_prompt_checkpoint_inkling_ring_;
  std::unique_ptr<void, HipFreeDeleter> d_prompt_checkpoint_inkling_conv_;
  bool prompt_checkpoint_inkling_captured_{false};
  // The rows are still in the live rings: nothing was copied.
  bool prompt_checkpoint_inkling_live_ring_{false};
  std::vector<float> h_verification_hidden_;
  std::vector<float> h_verification_logits_;
  std::vector<float> h_last_hidden_;
  float* d_verification_logits_{nullptr};
  detail::QwenTwoStageHead* two_stage_{nullptr};  // the model's
  std::optional<float> head_slack_;
  detail::KeptHeadRows last_kept_;
  detail::KeptHeadRows verification_kept_;
  // LFM2: one saved short-conv state per verification row (total_conv floats
  // each), so CommitVerificationChunk can accept a prefix without re-running
  // its rows; lfm2_rows_verified_ says the snapshots are current.
  float* d_lfm2_row_conv_{nullptr};
  bool lfm2_rows_verified_{false};
  // One saved conv state per verification row
  // (LoopSlotCount * ConvStateFloats floats each, inkling_verify_rows_ rows),
  // so CommitVerificationChunk can accept a prefix without re-running its rows;
  // inkling_rows_verified_ says the snapshots are current.
  // d_inkling_verify_logits_ is the compact prompt-pass output
  // (unpadded-vocab floats per row); the verification logits keep the padded
  // vocab_size stride the verifier indexes, so rows are expanded there.
  float* d_inkling_row_conv_{nullptr};
  float* d_inkling_verify_logits_{nullptr};
  std::size_t inkling_verify_rows_{0};
  // Device tap rows of the last verification pass (64 x tap x hidden F32);
  // written instead of h_verification_hidden_ on the device-tap path.
  float* d_inkling_verify_taps_{nullptr};
  std::size_t d_inkling_verify_taps_floats_{0};
  std::size_t last_verify_hidden_width_{0};
  bool last_verify_hidden_device_{false};
  bool inkling_rows_verified_{false};
  // SaveState's copy of the loop conv state; RestoreState puts
  // it back because the verify rows advance the live state in place.
  std::unique_ptr<void, HipFreeDeleter> d_inkling_saved_conv_;
  std::size_t inkling_saved_conv_floats_{0};
  // Muse Glimmer ring rollback: pre-verify copy of the ring slots for the
  // candidate positions of the last verification chunk, per ring layer:
  // fp32 K/V then fp16 K/V, token-major rows.
  std::unique_ptr<void, HipFreeDeleter> d_glimmer_ring_backup_;
  // Device array of GlimmerRingBackupLayer descriptors for the batched
  // save/restore launch over every sliding-window ring layer.
  std::unique_ptr<void, HipFreeDeleter> d_glimmer_ring_backup_layers_;
  std::size_t glimmer_ring_backup_layers_bytes_{0};
  std::size_t glimmer_ring_backup_bytes_{0};
  std::uint32_t glimmer_ring_backup_start_{0};
  std::uint32_t glimmer_ring_backup_rows_{0};
  std::uint32_t glimmer_ring_backup_kv_{0};
  std::uint32_t glimmer_ring_backup_layers_{0};
  bool glimmer_ring_backup_valid_{false};
  // The recurrent state as of each saved row of a prompt pass (ArmPromptRows),
  // and the row the executor stands at.
  struct PromptRow {
    std::uint32_t position{0};
    std::unique_ptr<void, HipFreeDeleter> conv, recurrent;
  };
  std::vector<PromptRow> prompt_rows_;
  const PromptRow* standing_row_{nullptr};
  // The dense prompt pass that ran last: `rows` of it, of which the first
  // piece of a pair took `first` (0 when it ran on its own). Its first rows
  // live in d_pair_rows_[0] and the rest in the arena's rows, so a row is
  // asked for through PromptPassRowDevice; a step that is not a prompt pass
  // clears the two, and a later row of that pass throws instead of reading.
  std::size_t prompt_pass_rows_{0};
  std::size_t prompt_pass_first_{0};
  // The first piece of the last prompt pass, however its rows lie now.
  std::size_t prompt_pair_first_{0};
  std::size_t verification_logits_capacity_{0};
  std::size_t last_verification_rows_{0};
  std::size_t last_hidden_offset_{0};
  std::uint64_t lfm2_short_split_passes_{0};
  float* d_target_layer_features_{nullptr};
  GpuSamplingWorkspace sampling_workspace_;
  // The NPU's part of the prompt pass; null = the GPU does all of it.
  std::unique_ptr<QwNpu> qw_npu_;
  std::unique_ptr<GlimmerNpu> glimmer_npu_;
  std::optional<tokenization::TokenId> next_token_;
  bool capture_prompt_hidden_{false};
  // First prompt row a capture request wants on the host; the drafter prime
  // only reads its window tail. Leading rows are left uncopied.
  std::uint32_t prompt_hidden_first_row_{0};
  bool replaying_ssm_state_{false};
};

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_QWEN_HIP_EXECUTOR_HPP_
