#ifndef SUPERROC_MODELS_QWEN_HIP_DFLASH_HPP_
#define SUPERROC_MODELS_QWEN_HIP_DFLASH_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/speculative/draft_backend.hpp"
#include "src/models/qwen/dflash_policy.hpp"
#include "src/models/qwen/dflash_weights.hpp"
#include "src/models/qwen/hip/dflash/draft_vocab_gate.hpp"
#include "src/models/qwen/hip/dflash/skipped_history.hpp"
#include "src/models/qwen/hip/dflash/value_width.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "src/models/qwen38_flash_next/draft_vocab.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/core/hip/direct_program.hpp"

namespace superroc::hip {

/// Optional synchronous host observation for the independent reference test.
/// The span is valid only during the callback; production leaves it empty.
using DFlashTrace =
    std::function<void(std::string_view, std::span<const float>)>;

class QwenDFlashGpuExecutor;

/// True when a drafter block's ffn_down GEMM can take
/// the producer-quantized int8 activation: a Q8_0 or native-WMMA-quant
/// weight (the prefill reads_q8_act gate), draft width within the shared
/// batch, and K a whole number of per-32 quantization blocks for the tiled
/// Q8_1 layout. That route measured slower with worse acceptance
/// and reverted the wiring; the predicate stays as the tested eligibility
/// gate (inkling2_dflash_ffn_int8_test) for a future attempt.
[[nodiscard]] bool QwenDflashFfnDownInt8Eligible(core::GgmlType type,
                                                 std::size_t batch,
                                                 std::size_t k) noexcept;

struct QwenDFlashContextRequest {
  QwenDFlashGpuExecutor* executor{nullptr};
  std::span<const float> features;
  std::uint32_t position{0};
  DFlashTrace trace;
};

struct QwenDFlashBlockRequest {
  QwenDFlashGpuExecutor* executor{nullptr};
  tokenization::TokenId anchor{0};
  std::uint32_t position{0};
  std::uint32_t draft_count{0};
  float temperature{0.0F};
  std::span<const float> uniforms;
  DFlashTrace trace;
  // Opt-in draft-vocab fallback: draft through the trimmed head plus this
  // request's rare-token table. False scores the full head. Ignored while
  // SUPERROC_DRAFT_VOCAB_FALLBACK is off.
  bool draft_subset{false};
  // Native Qwen4 greedy bridge only. All other batch callers retain their
  // original vocabulary and confidence behavior.
  bool compact_greedy{false};
  std::vector<float>* path_shares{nullptr};
};

class QwenDFlashGpuSnapshot final {
public:
  ~QwenDFlashGpuSnapshot();

  QwenDFlashGpuSnapshot(const QwenDFlashGpuSnapshot&) = delete;
  QwenDFlashGpuSnapshot& operator=(const QwenDFlashGpuSnapshot&) = delete;
  QwenDFlashGpuSnapshot(QwenDFlashGpuSnapshot&&) = delete;
  QwenDFlashGpuSnapshot& operator=(QwenDFlashGpuSnapshot&&) = delete;

  [[nodiscard]] std::size_t PayloadBytes() const noexcept {
    return payload_bytes_;
  }
  [[nodiscard]] std::uint32_t ValidContext() const noexcept {
    return valid_context_;
  }
  [[nodiscard]] std::size_t PersistentPayloadBytes() const;
  [[nodiscard]] std::size_t SerializePersistent(
      std::span<std::uint8_t> destination) const;

private:
  QwenDFlashGpuSnapshot() = default;

  void* d_k_{nullptr};
  void* d_v_{nullptr};
  // Recorded after the payload copies when the executor queues them without a
  // host wait; every reader waits for it.
  hipEvent_t ready_{nullptr};
  std::size_t elements_per_layer_{0};
  std::uint32_t num_layers_{0};
  std::uint32_t kv_width_{0};
  std::uint32_t max_context_{0};
  std::uint32_t valid_context_{0};
  std::uint32_t history_capacity_{0};
  std::size_t payload_bytes_{0};

  friend class QwenDFlashGpuExecutor;
};

/// Immutable GPU-visible DFlash / DFlash-2 model weights and topology.
class QwenDFlashGpuModel final {
public:
  ~QwenDFlashGpuModel();

  QwenDFlashGpuModel(const QwenDFlashGpuModel&) = delete;
  QwenDFlashGpuModel& operator=(const QwenDFlashGpuModel&) = delete;
  QwenDFlashGpuModel(QwenDFlashGpuModel&&) = delete;
  QwenDFlashGpuModel& operator=(QwenDFlashGpuModel&&) = delete;

  [[nodiscard]] static std::shared_ptr<const QwenDFlashGpuModel> Create(
      std::shared_ptr<const core::GgufReader> dflash_reader,
      std::shared_ptr<const QwenGpuModel> target_model,
      std::string* error_msg = nullptr);

  /// Creates a drafter whose target exists only as a GGUF. The tied token
  /// embedding and LM head are read from the target file instead of a resident
  /// Qwen target model; the draft topology (target layer taps, 10240-wide
  /// Raon-1 target states) comes from the drafter's own keys.
  [[nodiscard]] static std::shared_ptr<const QwenDFlashGpuModel>
  CreateWithSharedTarget(std::shared_ptr<const core::GgufReader> dflash_reader,
                         std::shared_ptr<const core::GgufReader> target_reader,
                         std::string* error_msg = nullptr);

  [[nodiscard]] const speculative::QwenDFlashWeights& GetWeights()
      const noexcept {
    return weights_;
  }
  [[nodiscard]] const core::ModelConfig& GetConfig() const noexcept {
    return weights_.config;
  }
  [[nodiscard]] const speculative::QwenDFlashConfig& GetDFlashConfig()
      const noexcept {
    return weights_.dflash_config;
  }
  [[nodiscard]] std::size_t GetPackedWeightBytes() const noexcept {
    return packed_weight_bytes_;
  }
  /// Resident Qwen target, present only for drafters created through Create.
  /// A shared-target drafter (CreateWithSharedTarget) has none; callers that
  /// need the target configuration must check HasTargetModel() first.
  [[nodiscard]] bool HasTargetModel() const noexcept {
    return target_model_ != nullptr;
  }
  [[nodiscard]] const QwenGpuModel& GetTargetModel() const noexcept {
    return *target_model_;
  }

private:
  QwenDFlashGpuModel(std::shared_ptr<const core::GgufReader> dflash_reader,
                     std::shared_ptr<const core::GgufReader> target_reader,
                     std::shared_ptr<const QwenGpuModel> target_model,
                     speculative::QwenDFlashWeights weights,
                     std::vector<void*> allocations,
                     std::size_t packed_weight_bytes);

  std::shared_ptr<const core::GgufReader> dflash_reader_;
  std::shared_ptr<const core::GgufReader> target_reader_;
  std::shared_ptr<const QwenGpuModel> target_model_;
  speculative::QwenDFlashWeights weights_;
  std::vector<void*> allocations_;
  std::size_t packed_weight_bytes_{0};
};

/// Session executor for GPU DFlash / DFlash-2 parallel block drafting.
class QwenDFlashGpuExecutor final {
public:
  ~QwenDFlashGpuExecutor();

  QwenDFlashGpuExecutor(const QwenDFlashGpuExecutor&) = delete;
  QwenDFlashGpuExecutor& operator=(const QwenDFlashGpuExecutor&) = delete;
  QwenDFlashGpuExecutor(QwenDFlashGpuExecutor&&) = delete;
  QwenDFlashGpuExecutor& operator=(QwenDFlashGpuExecutor&&) = delete;

  [[nodiscard]] static std::unique_ptr<QwenDFlashGpuExecutor> Create(
      std::shared_ptr<const QwenDFlashGpuModel> model,
      std::uint32_t max_context = 4096, std::string* error_msg = nullptr);

  void Reset() noexcept;

  /// Trims the draft unembed and the DSpark markov scan to the head rows
  /// [0, H) plus the special-token tail [T, V) of the drafter vocab. An empty
  /// trim (draft_rows_ == 0) keeps the full head. Called once by the backend
  /// once the executor exists.
  void ConfigureDraftVocab(const std::vector<std::uint32_t>& special_ids);

  // The Qwen4 bridge supplies its own kernel adapter. Standalone DFlash,
  // DSpark and other Qwen clients have no link dependency on the target.
  using Draft77Op = bool (*)(unsigned, const models::QwenTensorRef&,
                             const models::QwenTensorRef*, const float*, float*,
                             std::size_t, std::size_t, std::size_t, void*,
                             std::size_t, hipStream_t);
  void SetDraft77(unsigned mode, Draft77Op op) noexcept {
    draft77_mode_ = mode;
    draft77_op_ = op;
  }

  /// Confidence of the selected transition-corrected path on the shortlist.
  void SetBias84(std::span<const std::uint32_t> ids, float bias) {
    seen84_.assign(ids.begin(), ids.end());
    bias84_ = bias;
  }
  void SetGreedyPathShare(bool enabled) noexcept {
    greedy_path_share_ = enabled;
  }
  /// Greedy selector blocks report each slot's top-1 softmax probability over
  /// the scanned vocabulary as its confidence (the same scan the
  /// SUPERROC_DFLASH_P_MIN gate uses), whenever the caller asks for
  /// confidences. The proposed tokens do not change.
  void SetGreedySlotProbabilities(bool enabled) noexcept {
    greedy_slot_probabilities_ = enabled;
  }

  /// The same probability for sampled blocks. It does not depend on what was
  /// drawn, so a width chosen from it leaves the reply's distribution alone;
  /// without this a sampled slot reports the drawn token's own probability.
  void SetSampledSlotProbabilities(bool enabled) noexcept {
    sampled_slot_probabilities_ = enabled;
  }

  /// Applies `x = tanhf(x / cap) * cap` to the draft head's logits before
  /// any consumer reads them (see head_softcap_). 0 disables.
  void SetHeadSoftcap(float cap) noexcept { head_softcap_ = cap; }

  /// Per-request rare-token table for the opt-in draft-vocab fallback
  /// (SUPERROC_DRAFT_VOCAB_FALLBACK=1): up to kDFlashDraftTableRows head
  /// rows gathered from the request's own committed tokens outside the
  /// trimmed rows, scored after the prefix and the tail. The buffers exist
  /// only when the switch is on and a trim is active. ClearDraftRows masks
  /// slots [first, kDFlashDraftTableRows) with id -1; AppendDraftRows fills
  /// slots from `first` and gathers their head rows.
  void ClearDraftRows(std::uint32_t first);
  void AppendDraftRows(std::uint32_t first, std::span<const std::int32_t> ids);
  [[nodiscard]] std::uint32_t DraftHeadRows() const noexcept {
    return draft_head_rows_;
  }
  [[nodiscard]] std::uint32_t DraftTailStart() const noexcept {
    return draft_tail_start_;
  }
  [[nodiscard]] bool DraftTableReady() const noexcept {
    return d_draft_ids_ != nullptr;
  }

  /// Consume committed rows in device memory. All reads are finished on
  /// return so a different stream may reuse the capture buffer immediately.
  bool InjectDeviceRows(std::span<const float> device_features,
                        std::uint32_t position, std::uint32_t rows);

  /// Device spans into one completed capture. The target may recycle its
  /// buffer on return. A failed write invalidates the whole draft cohort.
  static void InjectDeviceRowsBatch(
      std::span<const QwenDFlashContextRequest> requests);

  /// Queues context injection and snapshot copies without waiting for the
  /// GPU: injected features are first copied to a device stage in one upload
  /// (the host waits for that upload only), the projections and snapshot
  /// copies stay on this executor's stream, and readers of a snapshot wait
  /// for its ready event. Values and stream order are unchanged.
  void EnableAsyncInjection();
  /// Waits for queued work on this executor's stream (before another stream
  /// reads its cache).
  void Settle() const;

  /// Ingests target multi-layer hidden states and injects K/V into the draft
  /// cache.
  bool InjectTargetContext(std::span<const float> target_features,
                           std::uint32_t position, std::uint32_t num_tokens,
                           const DFlashTrace& trace = {});

  /// Advances the committed context over [position, position + num_tokens)
  /// without injecting those rows. The drafter's attention only reads the last
  /// history_capacity_ rows, so callers with a known final prompt length may
  /// skip the leading rows that can never enter that window. The skipped ring
  /// slots are zeroed so a mid-prompt snapshot restored into a shorter
  /// continuation attends defined values instead of stale memory.
  bool SkipTargetContext(std::uint32_t position, std::uint32_t num_tokens);

  /// Commits device rows without projecting them yet: a few rows are copied
  /// aside and join the cache together at the next FlushStagedRows (which a
  /// proposal needs first). A drafter that sits out many rounds then costs
  /// one small copy per round. Large batches inject at once.
  bool StageDeviceRows(std::span<const float> features, std::uint32_t position,
                       std::uint32_t rows);
  /// Projects every row set aside by StageDeviceRows.
  bool FlushStagedRows();

  /// Projects committed features together and writes each private cache at
  /// its original absolute positions. Reuses the coordinator's scalar scratch.
  static void InjectTargetContextBatch(
      std::span<const QwenDFlashContextRequest> requests);

  /// Executes non-causal parallel block diffusion drafting.
  [[nodiscard]] std::vector<tokenization::TokenId> ForwardBlock(
      tokenization::TokenId anchor_token, std::uint32_t current_pos,
      std::uint32_t draft_count, float temperature = 0.0F,
      std::span<const float> sample_uniforms = {},
      std::vector<float>* out_confidences = nullptr,
      std::vector<tokenization::TokenId>* out_candidate_ids = nullptr,
      std::vector<float>* out_candidate_probabilities = nullptr,
      const DFlashTrace& trace = {}, bool draft_subset = false);

  /// Shared projections with independent attention, convolution and selector
  /// boundaries. A single request retains the ordinary block execution.
  [[nodiscard]] static std::vector<speculative::DraftProposal>
  ForwardBlockBatch(std::span<const QwenDFlashBlockRequest> requests);

  [[nodiscard]] std::unique_ptr<QwenDFlashGpuSnapshot> SaveSnapshot() const;
  void RestoreSnapshot(const QwenDFlashGpuSnapshot& snapshot);
  void RestorePersistentSnapshot(std::span<const std::uint8_t> payload);
  [[nodiscard]] std::size_t StateBytes() const noexcept;
  [[nodiscard]] std::size_t SnapshotPayloadBytes() const noexcept;
  [[nodiscard]] std::size_t SnapshotPayloadBytesAt(
      std::uint32_t position) const noexcept;
  [[nodiscard]] QwenGpuMemoryUsage GetMemoryUsage() const noexcept;
  [[nodiscard]] static QwenGpuMemoryUsage EstimateMemoryUsage(
      const QwenDFlashGpuModel& model, std::uint32_t max_context,
      std::size_t max_batch_width = 1);
  /// True when a drafter of this model queues its context injection and
  /// snapshots without host waits (a Flint target, unless
  /// SUPERROC_FLINT_DRAFT_ASYNC=0); its backend enables it at creation.
  [[nodiscard]] static bool UsesAsyncInjection(
      const QwenDFlashGpuModel& model) noexcept;
  /// Device bytes the asynchronous injection adds per session: the feature
  /// stage (window plus one injection chunk) and the spare full-window
  /// snapshot pair. Counted in the scratch claim and in measured scratch.
  [[nodiscard]] static std::size_t AsyncInjectionBytes(
      const QwenDFlashGpuModel& model, std::uint32_t max_context) noexcept;

  [[nodiscard]] std::size_t GetHiddenSize() const noexcept {
    return model_->GetConfig().hidden_size;
  }
  [[nodiscard]] std::size_t GetTargetFeaturesSize() const noexcept {
    return model_->GetDFlashConfig().EncoderInputWidth(GetHiddenSize());
  }
  [[nodiscard]] std::uint32_t GetInjectedContextLength() const noexcept {
    return injected_context_len_;
  }
  /// Rows of drafter history the attention window can still read. The ring
  /// keeps the last history_capacity_ committed rows.
  [[nodiscard]] std::uint32_t GetHistoryCapacity() const noexcept {
    return history_capacity_;
  }
  [[nodiscard]] const QwenDFlashGpuModel& GetModel() const noexcept {
    return *model_;
  }

private:
  QwenDFlashGpuExecutor(std::shared_ptr<const QwenDFlashGpuModel> model,
                        std::uint32_t max_context);

  static void InjectContextBatchImpl(
      std::span<const QwenDFlashContextRequest> requests, bool device_input);
  bool InjectTargetContextChunk(std::span<const float> target_features,
                                std::uint32_t position,
                                std::uint32_t num_tokens,
                                const DFlashTrace& trace,
                                const float* device_features = nullptr,
                                bool short_injection = false);
  void Allocate();
  void Free() noexcept;
  [[nodiscard]] static std::size_t BatchScratchBytes(
      const QwenDFlashGpuModel& model, std::size_t rows);
  void PrewarmBlockGemms();
  // Enqueues one proposal block (embedding through selector) on stream_
  // without readbacks or a host wait, and returns the effective draft
  // count (the markov confidence gate may shrink it). ForwardBlock wraps
  // it with uploads, readbacks and the final sync.
  [[nodiscard]] std::uint32_t EnqueueBlock(
      std::uint32_t block_count, std::uint32_t draft_count,
      std::uint32_t current_pos, float temperature, bool dspark_anchor,
      bool trimmed, bool use_shortlist, bool use_table, bool selector_p_gate,
      bool want_candidates, bool want_candidate_probabilities, bool path_share,
      const std::uint32_t* presence84, const DFlashTrace& trace);
  // EnqueueBlock's body on stream_; `captured` runs the graph-captured
  // form (position read from d_current_pos_, independent projections
  // marked for the direct scheduler, drafts published to host memory).
  [[nodiscard]] std::uint32_t EnqueueBlockLaunched(
      std::uint32_t block_count, std::uint32_t draft_count,
      std::uint32_t current_pos, float temperature, bool dspark_anchor,
      bool trimmed, bool use_shortlist, bool use_table, bool selector_p_gate,
      bool want_candidates, bool want_candidate_probabilities, bool path_share,
      const std::uint32_t* presence84, const DFlashTrace& trace, bool captured);
  // Waits for the pass EnqueueBlock just started: the direct queue when
  // it replayed a program, the draft stream otherwise.
  [[nodiscard]] bool SettleDraftPass();
  void RunBlockGemm(const models::QwenTensorRef& weight, const float* input,
                    float* output, std::size_t batch_size,
                    std::size_t output_size, std::size_t input_size);
  void RunInjectGemm(const models::QwenTensorRef& weight, const float* input,
                     float* output, std::size_t num_tokens,
                     std::size_t output_size, std::size_t input_size,
                     bool allow_batched = false);

  std::shared_ptr<const QwenDFlashGpuModel> model_;
  std::uint32_t max_context_{4096};
  std::uint32_t injected_context_len_{0};
  DFlashSkippedHistory skipped_history_;
  /// Rows committed but not projected yet (StageDeviceRows).
  static constexpr std::uint32_t kStagedRows = 64;
  float* d_staged_{nullptr};
  std::uint32_t staged_rows_{0};
  std::uint32_t history_capacity_{0};
  std::uint32_t injection_capacity_{0};
  hipStream_t stream_{nullptr};
  // EnableAsyncInjection: device stage for one injection's rows and the
  // event the host waits on before its source may change.
  bool async_inject_{false};
  float* d_feature_stage_{nullptr};
  std::size_t feature_stage_rows_{0};
  hipEvent_t stage_copied_{nullptr};
  // One spare pair of full-window snapshot buffers (K and V), refilled by a
  // helper thread after a snapshot takes it.
  [[nodiscard]] bool TakeSpareSnapshotBuffers(void** k, void** v) const;
  void RefillSpareSnapshotBuffers() const;
  std::size_t spare_bytes_{0};
  mutable std::mutex spare_mutex_;
  mutable std::mutex spare_fill_mutex_;
  mutable void* spare_k_{nullptr};
  mutable void* spare_v_{nullptr};
  mutable std::future<void> spare_fill_;
  hipblasHandle_t hipblas_handle_{nullptr};
  std::unique_ptr<HipblasLtGemm> hipblaslt_gemm_;

  // GPU Allocations for draft KV cache
  std::vector<float*> d_injected_k_;
  std::vector<float*> d_injected_v_;

  // GPU Scratch buffers
  float* d_target_features_{nullptr};
  float* d_fused_features_{nullptr};
  float* d_block_hidden_{nullptr};
  float* d_block_normed_{nullptr};
  float* d_conv_hidden_{nullptr};
  float* d_dynamic_coefficients_{nullptr};
  float* d_q_{nullptr};
  float* d_k_block_{nullptr};
  float* d_v_block_{nullptr};
  float* d_attn_out_{nullptr};
  // Partial rows of the split attention route (long histories).
  float* d_attn_split_{nullptr};
  std::size_t attn_split_elements_{0};
  float* d_ffn_gate_{nullptr};
  float* d_ffn_up_{nullptr};
  float* d_ffn_down_{nullptr};
  float* d_logits_{nullptr};
  // Trimmed draft vocabulary: rows [0, draft_head_rows_) plus
  // [draft_tail_start_, vocab_size). Zero means the full head.
  bool greedy_slot_probabilities_{false};
  bool sampled_slot_probabilities_{false};
  // The TARGET's final-logit softcap applied to the draft head's logits
  // (a drafter tied to a softcapped target, the gemma4 31B:
  // tanh(x/30)*30). 0 = off. Monotone, so greedy and the candidate list
  // are unchanged; only the sampled distribution is bounded like the
  // target's own head.
  float head_softcap_{0.0F};
  std::vector<std::uint32_t> seen84_;
  float bias84_{};
  bool greedy_path_share_{false};
  std::uint32_t draft_head_rows_{0};
  std::uint32_t draft_tail_start_{0};
  std::uint32_t draft_rows_{0};
  std::size_t draft_row_bytes_{0};
  float* d_logits_tail_{nullptr};
  // Opt-in rare-token table (see ClearDraftRows): gathered head rows, their
  // token ids (-1 masks an empty slot) and their per-slot logits. Null
  // while SUPERROC_DRAFT_VOCAB_FALLBACK is off.
  std::uint8_t* d_draft_rows_{nullptr};
  std::int32_t* d_draft_ids_{nullptr};
  float* d_draft_logits_{nullptr};
  std::vector<std::int32_t> draft_upload_;
  float* d_selector_hidden_{nullptr};
  std::uint32_t* d_selector_candidate_ids_{nullptr};
  float* d_selector_candidate_probabilities_{nullptr};
  float* d_selector_uniforms_{nullptr};
  float* d_confidences_{nullptr};
  // Top-1 probability gate (SUPERROC_DFLASH_P_MIN): the selector vocabulary
  // scan's per-(row, block) (max, sum-of-exp), one pair per block.
  float* d_selector_lse_max_{nullptr};
  float* d_selector_lse_sum_{nullptr};
  // Activation-quantization scratch for the WMMA form of the 2-bit
  // shortlist head GEMV (SUPERROC_DFLASH_SHORTLIST=2).
  std::uint8_t* d_q2_act_scratch_{nullptr};
  std::size_t q2_act_scratch_bytes_{0};
  // Radix top-cap select scratch, sized for block_size
  // proposal rows; passed on the capped 2-bit shortlist route unless
  // SUPERROC_DFLASH_RADIX=0.
  std::uint8_t* d_radix_scratch_{nullptr};
  std::size_t radix_scratch_bytes_{0};
  // Draft ids occupy [1, block_size]. Confidences start at [block_size + 1]
  // (d_confidences_ points into this allocation). The extra slot lets a
  // block that drafts every row, including the anchor row, store that last
  // id without overlapping the confidence span. Readback copies the two
  // spans separately.
  std::uint32_t* d_out_token_{nullptr};
  // Pinned host mirror: [block_size] upload slots, then room for a
  // block_size token readback. The presence bitset, when used, follows.
  std::uint32_t* h_block_io_{nullptr};
  // Captured draft pass (SUPERROC_DFLASH_DIRECT): one program per
  // (rows, shape) key, replayed on the direct queue or as a graph. The
  // pass position is read from d_current_pos_, which the host rewrites
  // before every replay; keys that fail to capture or build keep the
  // launched route for the rest of the executor's life.
  struct DraftProgram {
    hipGraphExec_t exec{nullptr};
    std::shared_ptr<DirectProgram> direct;
    std::uint32_t draft_count{0};
  };
  using DraftProgramKey = std::array<std::uint64_t, 14>;
  std::map<DraftProgramKey, DraftProgram> draft_programs_;
  std::set<DraftProgramKey> draft_program_failed_;
  std::uint32_t* d_current_pos_{nullptr};
  // How the last EnqueueBlock pass completes: 0 stream, 1 graph on the
  // stream, 2 direct queue (active_direct_ owns the wait).
  int draft_settle_{0};
  std::shared_ptr<DirectProgram> active_direct_;
  // Coherent draft readback: h_publish_ is mapped host memory, d_publish_
  // its device alias; the publish kernel writes tokens, confidences,
  // candidate ids and probabilities at block_size-strided offsets.
  // publish_enqueued_ says the last pass ended with that kernel.
  std::uint32_t* h_publish_{nullptr};
  std::uint32_t* d_publish_{nullptr};
  bool publish_enqueued_{false};
  hip_bfloat16* d_bf16_input_{nullptr};
  unsigned draft77_mode_{0};
  unsigned draft77_seen_{0};
  Draft77Op draft77_op_{nullptr};
  std::size_t scratch_bytes_{0};
  void* d_batch_scratch_{nullptr};
  std::size_t batch_scratch_bytes_{0};
};

struct QwenDFlashGpuDraftConfig {
  std::uint32_t max_context{4096};
  std::uint32_t max_draft_tokens{7};
  speculative::DFlashDraftPolicy policy{
      speculative::DFlashDraftPolicy::kAdaptive};
  // The target verifies more rows without reading more weights (FP4).
  bool flat_verify{false};
  // The TARGET's final-logit softcap applied to the draft head's logits
  // (the gemma4 31B caps at tanh(x/30)*30; a drafter tied to that head
  // scores the distribution it was trained on). 0 = off.
  float head_softcap{0.0F};
};

/// Adapts the GPU DFlash executor to the repository's IDraftBackend speculative
/// interface.
class QwenDFlashGpuDraftBackend final : public speculative::IDraftBackend {
public:
  ~QwenDFlashGpuDraftBackend() override = default;

  [[nodiscard]] static std::unique_ptr<QwenDFlashGpuDraftBackend> Create(
      std::shared_ptr<const QwenDFlashGpuModel> model,
      QwenDFlashGpuDraftConfig config = {}, std::string* error_msg = nullptr);

  [[nodiscard]] static std::unique_ptr<QwenDFlashGpuDraftBackend>
  CreateFromGguf(std::string_view dflash_model_path,
                 std::shared_ptr<const QwenGpuModel> target_model,
                 QwenDFlashGpuDraftConfig config = {},
                 std::string* error_msg = nullptr);

  [[nodiscard]] std::string_view Name() const noexcept override {
    return "QwenDFlashGpuDraftBackend";
  }

  [[nodiscard]] bool RequiresTargetHiddenStates() const noexcept override {
    return true;
  }

  [[nodiscard]] std::span<const std::uint32_t> TargetHiddenLayerIds()
      const noexcept override {
    return executor_->GetModel().GetDFlashConfig().target_layer_ids;
  }

  [[nodiscard]] bool PrimeTargetContext(
      const speculative::DraftTargetContext& context) override;
  [[nodiscard]] bool AppendTargetContext(
      const speculative::DraftTargetContext& context,
      std::uint32_t position) override;

  /// Drafter history rows the attention window can still read.
  [[nodiscard]] std::uint32_t TargetHistoryCapacity() const noexcept override {
    return executor_->GetHistoryCapacity();
  }

  /// The position the next AppendTargetContext accepts with this backend's
  /// own capture layout: the injected context length plus the pending
  /// committed rows, while primed and between proposals. Cold or mid-proposal
  /// is unknown.
  [[nodiscard]] std::optional<std::uint32_t> TargetContextPosition()
      const noexcept override {
    if (!primed_ || proposal_active_) {
      return std::nullopt;
    }
    const std::size_t width = executor_->GetTargetFeaturesSize();
    if (width == 0 || pending_target_features_.size() % width != 0) {
      return std::nullopt;
    }
    return executor_->GetInjectedContextLength() +
           static_cast<std::uint32_t>(pending_target_features_.size() / width);
  }

  [[nodiscard]] bool CanStartInsidePrompt() const noexcept override {
    return cold_append_;
  }

  /// Advances the committed draft context over [position, position +
  /// num_tokens) without injecting those rows (see
  /// QwenDFlashGpuExecutor::SkipTargetContext).
  [[nodiscard]] bool SkipTargetContext(std::uint32_t position,
                                       std::uint32_t num_tokens);

  void UpdateTargetHidden(std::span<const float> hidden) override;

  [[nodiscard]] speculative::DraftProposal Propose(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens) override;
  [[nodiscard]] speculative::DraftProposal ProposeSampled(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens, float temperature,
      std::uint64_t* rng_state) override;
  /// True for every target: ProposeSampled returns the exact proposal
  /// distribution, so drafted sampled requests keep the target's output
  /// distribution.
  [[nodiscard]] bool SupportsSampledProposals() const noexcept override {
    return sampled_proposals_;
  }
  /// Inkling 2 verify passes may leave their tap rows on the device
  /// (SUPERROC_INK_ROWS2 bit 3); this backend copies them to its host pending
  /// rows, so it takes both forms.
  [[nodiscard]] bool SupportsDeviceTargetHidden() const noexcept override {
    return device_target_hidden_;
  }
  void UpdateTargetHiddenDevice(const float* device_row,
                                std::size_t width) override;
  [[nodiscard]] std::vector<speculative::DraftProposal> ProposeBatch(
      std::span<const speculative::DraftProposalRequest> requests) override;

  void AcceptFeedback(std::span<const tokenization::TokenId> accepted,
                      tokenization::TokenId correction_token) override;

  [[nodiscard]] std::size_t SnapshotPayloadBytes() const override;
  [[nodiscard]] std::optional<std::size_t> SnapshotPayloadBytesAt(
      std::uint32_t position) const override;
  [[nodiscard]] std::unique_ptr<speculative::IDraftBackendSnapshot> Snapshot()
      const override;
  void RestoreSnapshot(
      const speculative::IDraftBackendSnapshot& snapshot) override;
  void RestorePersistentSnapshot(
      std::span<const std::uint8_t> payload) override;

  void Reset() noexcept override;
  void BeginRequest() noexcept override {
    controller_.Reset();
    prices_.StartReply();
  }
  void SetRepeatable(bool repeatable) noexcept override {
    prices_.SetRepeatable(repeatable);
  }
  /// The most recent verification has not yet injected these target rows.
  /// Discard them when the target returns to its saved verification frontier.
  void DiscardPendingTargetContext(std::uint32_t position);

  [[nodiscard]] QwenGpuMemoryUsage GetMemoryUsage() const noexcept {
    return executor_->GetMemoryUsage();
  }

private:
  void InjectPendingFeatures(std::uint32_t position);
  [[nodiscard]] std::uint32_t PendingFeatureCount(std::uint32_t position) const;
  QwenDFlashGpuDraftBackend(std::unique_ptr<QwenDFlashGpuExecutor> executor,
                            QwenDFlashGpuDraftConfig config);
  [[nodiscard]] speculative::DraftProposal ProposeImpl(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens, float temperature,
      std::uint64_t* rng_state);
  /// Opt-in draft-vocab fallback: tables this request's newly committed
  /// rare tokens on the executor and reports whether this cycle may draft
  /// through the trimmed head plus the table. False (the full head) when
  /// the switch is off, the cycle is not eligible, the anchor is untabled,
  /// or more than one of the last 32 committed tokens was a miss.
  [[nodiscard]] bool UseDraftSubset(
      std::span<const tokenization::TokenId> tokens, std::uint32_t position,
      bool allowed);

  std::unique_ptr<QwenDFlashGpuExecutor> executor_;
  QwenDFlashGpuDraftConfig config_;
  speculative::DFlashLengthController controller_;
  std::vector<float> pending_target_features_;
  std::vector<tokenization::TokenId> proposed_tokens_;
  // Opt-in draft-vocab fallback state: this request's rare-token table and
  // miss window. Stale after Reset or a snapshot restore, which rebuilds
  // the table from the committed tokens on the next proposal.
  models::qwen38_flash_next::MtpDraftVocab draft_vocab_;
  std::vector<std::int32_t> draft_added_;
  bool draft_vocab_stale_{true};
  bool primed_{false};
  bool proposal_active_{false};
  bool sampled_proposals_{true};
  bool device_target_hidden_{false};
  // Inkling 2 cold append: a request that resumes a context this drafter has
  // no rows for (the previous request ran target-only and reset it) starts at
  // that position over a zeroed history. Proposals stay off until the
  // committed position reaches this floor, one attention window past the
  // hole, so no draft reads a zeroed row. 0 = no hole.
  // Inkling 2 draft width by expected value (value_width.hpp): the accept
  // rates this server has learned, kept across requests, and the kept slots'
  // probabilities of the round awaiting feedback.
  bool width_value_{false};
  // Flint target: the value width reads kFlintVerifyMs (value_width.hpp).
  bool flint_verify_costs_{false};
  DFlashValueWidth value_table_;
  std::vector<float> value_last_p_;
  // Inkling 2, one request in the pass: widths by its own prices
  // (DFlashPricedWidth). SUPERROC_INK_DFLASH_WIDTH=table keeps the rule above.
  bool priced_width_{false};
  // The next proposal is one of several in its pass.
  bool shared_pass_{false};
  DFlashReplyPrices prices_;
  bool priced_round_{false};
  bool priced_round_sampled_{false};
  std::uint32_t priced_position_{0};
  // Calibrated width (SUPERROC_INK_DFLASH_WIDTH_CAL=1): a
  // calibrated policy with live-measured cycle costs. Default off, so
  // the served path is bit-identical without the env.
  bool width_cal_{false};
  DFlashCalibratedWidth value_cal_table_;
  // Coupled-proposal (sampled) calibration: seeded beside the greedy one,
  // trained, and used by the calibrated width.
  DFlashCalibratedWidth value_cal_sampled_{true};
  double cal_verify_ms_[4][9]{};
  double cal_draft_ms_[4][8]{};
  double cal_plain_ms_[4]{};
  double cal_gain_{0.5};
  int cal_since_{0};
  bool cal_round_active_{false};
  std::uint64_t cal_propose_ns_{0};
  std::uint64_t cal_empty_ns_{0};
  bool cal_have_empty_{false};
  std::uint32_t cal_last_empty_depth_{0};
  std::uint32_t cal_last_depth_{0};
  std::size_t cal_last_keep_{0};
  std::vector<float> cal_last_p_;

  void CalMarkPlain(std::uint32_t pos) noexcept;
  // Rows one Inkling verify pass can leave on the device (its tap buffer).
  static constexpr std::size_t kMaxDeviceRows = 64;
  bool cold_append_{false};
  std::uint32_t draft_floor_{0};
  std::vector<float> device_rows_;
};

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_QWEN_HIP_DFLASH_HPP_
