#if defined(ENGINE_ENABLE_HIP)
#include "src/models/qwen/hip/executor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/core/canonical.hpp"
#include "src/core/hip/detail/dispatch_telemetry.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"  // detach.
#include "src/models/flint/hip/flint_decode.hpp"
#include "src/models/lfm2/hip/lfm2_npu.hpp"
#include "src/models/llama/hip/llama_npu.hpp"
#include "src/models/llama/spm_tokenizer.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/detail/cpu_prefix.hpp"
#include "src/models/qwen/hip/detail/kept_draw.hpp"
#include "src/npu/npu_config.hpp"

namespace superroc::hip {
namespace {

const QwenGpuModel& RequireModel(
    const std::shared_ptr<const QwenGpuModel>& model) {
  if (model == nullptr) {
    throw std::invalid_argument("Qwen GPU model must not be null");
  }
  return *model;
}

[[nodiscard]] detail::HipGraphCaptureKey BuildGraphCaptureKey(
    const models::QwenModelWeights& weights, const QwenExecutionPolicy& policy,
    std::uint32_t max_context) noexcept {
  const auto& config = weights.config;
  std::uint64_t workload = BeginQwenGraphWorkloadIdentity();
  const std::uint64_t fields[] = {
      config.num_layers,
      config.hidden_size,
      config.intermediate_size,
      config.num_attention_heads,
      config.num_key_value_heads,
      config.head_dim,
      config.vocab_size,
      max_context,
      1U,  // Captured decode always computes logits.
  };
  for (const std::uint64_t field : fields) {
    workload = ExtendQwenGraphWorkloadIdentity(workload, field);
  }
  for (std::uint32_t layer_index = 0; layer_index < config.num_layers;
       ++layer_index) {
    const auto& layer = weights.layers[layer_index];
    const auto resolution = ResolveQwenLayerRouteWithReasons(
        policy, QwenExecutionMode::kDecode, layer.is_full_attention);
    workload = ExtendQwenGraphWorkloadIdentity(workload,
                                               resolution.plan.Fingerprint());
  }
  return {
      .execution_identity = policy.Fingerprint(),
      .workload_identity = workload,
  };
}

}  // namespace

QwenGpuExecutor::QwenGpuExecutor(std::shared_ptr<const QwenGpuModel> model,
                                 std::uint32_t max_context,
                                 QwenExecutionPolicy policy)
    : model_(std::move(model)),
      weights_(RequireModel(model_).GetWeights()),
      tokenizer_(model_->GetConfig().llama ? nullptr : &model_->GetTokenizer()),
      policy_(policy),
      arena_(weights_.config, max_context, policy_),
      graph_key_(BuildGraphCaptureKey(weights_, policy_, max_context)),
      h_logits_(weights_.config.vocab_size, 0.0F) {
  // Attach this stream to a slot set at load (growing the table when
  // the process never configured a count) and warm any new set's buffers
  // now: a first hipMalloc inside a captured decode step poisons the capture,
  // and an unattached stream would decline to a different arithmetic than
  // the executor that owns set 0.
  AttachAndWarmRocmFp4ExecutorSet(arena_.stream, weights_, weights_.config);
  // Flint: F16 router side copy, filled on the arena stream before any step
  // or capture (no-op for every other config).
  PrepareFlintRouterF16(arena_, weights_);
  // K-quant MoE scratch, allocated once here (never in-step).
  // R=512 covers decode (1), verify batches and prefill sub-chunks.
  {
    bool need = false;
    for (const auto& l : weights_.layers) {
      if (l.moe_kquant) {
        need = true;
        break;
      }
    }
    if (need) {
      constexpr std::size_t R = QwenGpuArena::kMoeSlotRows;
      const std::size_t used = weights_.config.expert_used_count;
      const std::size_t hidden = weights_.config.hidden_size;
      const std::size_t ff = weights_.config.expert_feed_forward_length;
      const std::size_t ffs = weights_.config.expert_shared_feed_forward_length;
      HIP_CHECK(
          hipMalloc(&arena_.d_moe_slot_y, R * used * hidden * sizeof(float)));
      HIP_CHECK(hipMalloc(&arena_.d_moe_gate_e, R * used * ff * sizeof(float)));
      HIP_CHECK(hipMalloc(&arena_.d_moe_up_e, R * used * ff * sizeof(float)));
      HIP_CHECK(hipMalloc(&arena_.d_moe_shexp_h, R * ffs * sizeof(float)));
      const std::size_t max_batch = arena_.GetMaxBatch();
      HIP_CHECK(
          hipMalloc(&arena_.d_moe_shexp_gate, max_batch * ffs * sizeof(float)));
      HIP_CHECK(
          hipMalloc(&arena_.d_moe_shexp_act, max_batch * ffs * sizeof(float)));
    }
  }
  AllocateGpuSamplingWorkspace(&sampling_workspace_, weights_.config.vocab_size,
                               max_context);
  detail::EmitQwenExecutionPolicy(policy_.Fingerprint());
  if (model_->CpuLayers())
    cpu_prefix_ = std::make_shared<CpuPrefix>(
        weights_.config, model_->CpuLayers(), arena_.GetMaxContext());
  PrepareInt4Route();
  // Room for one more session stays free.
  two_stage_ =
      model_->TwoStageHead(GetMemoryUsage().TotalBytes(), arena_.stream);
  PrepareNpu();
}

void QwenGpuExecutor::PrepareNpu() {
  std::string why;
  if (weights_.config.attention_only ||
      (weights_.config.lfm2 &&
       lfm2_npu::Eligible(weights_, core::GetEnv("SUPERROC_NPU"),
                          core::CanonicalCacheOn(), model_->CpuLayers(),
                          arena_.GetMaxBatch())) ||
      (weights_.config.llama &&
       llama_npu::Eligible(weights_, core::GetEnv("SUPERROC_NPU"),
                           core::CanonicalCacheOn(), model_->CpuLayers(),
                           arena_.GetMaxBatch()))) {
    glimmer_npu_ =
        GlimmerNpu::Create(weights_, arena_.GetMaxBatch(), arena_.stream, &why);
    if (glimmer_npu_ == nullptr && why != "off") {
      std::fprintf(stderr, "superroc: npu prefill off: %s\n", why.c_str());
    }
    return;
  }
  const char* pair = ::superroc::core::GetEnv("SUPERROC_PROMPT_PAIR");
  const int halves = pair != nullptr && std::string_view(pair) == "0" ? 1 : 2;
  // A prompt's longest pass may hold more rows than the NPU's program. The
  // NPU is made for the program's rows; a longer pass runs on the GPU alone.
  qw_npu_ = QwNpu::Create(
      weights_, std::min(arena_.GetMaxBatch(), ::superroc::npu::kProgramRows),
      halves, arena_.stream, &why);
  if (qw_npu_ == nullptr && why != "off") {
    std::fprintf(stderr, "superroc: npu prefill off: %s\n", why.c_str());
  }
}

QwenGpuExecutor::~QwenGpuExecutor() {
  (void)hipStreamSynchronize(arena_.stream);
  // Release this session's slot set (and any helper alias
  // pointing at it) before the arena destroys the stream.
  (void)superroc_fp4_slot_stream_detach(arena_.stream);
  for (const auto event : prefill_events_) {
    if (event)
      (void)hipEventDestroy(event);
  }
  if (d_verification_logits_ != nullptr) {
    (void)hipFree(d_verification_logits_);
  }
  if (d_lfm2_row_conv_ != nullptr) {
    (void)hipFree(d_lfm2_row_conv_);
  }
  if (d_inkling_row_conv_ != nullptr) {
    (void)hipFree(d_inkling_row_conv_);
  }
  if (d_inkling_verify_logits_ != nullptr) {
    (void)hipFree(d_inkling_verify_logits_);
  }
  if (d_inkling_verify_taps_ != nullptr) {
    (void)hipFree(d_inkling_verify_taps_);
  }
  FreeGpuSamplingWorkspace(&sampling_workspace_);
}

void QwenGpuExecutor::EnsureVerificationLogits(std::size_t batch_size) {
  if (batch_size <= verification_logits_capacity_) {
    return;
  }
  if (d_verification_logits_ != nullptr) {
    HIP_CHECK(hipFree(d_verification_logits_));
    d_verification_logits_ = nullptr;
  }
  verification_logits_capacity_ = 0;
  HIP_CHECK(hipMalloc(&d_verification_logits_,
                      batch_size * weights_.config.vocab_size * sizeof(float)));
  verification_logits_capacity_ = batch_size;
}

QwenGpuMemoryUsage QwenGpuExecutor::EstimateMemoryUsage(
    const core::ModelConfig& config, std::uint32_t max_context,
    QwenExecutionPolicy policy) {
  auto usage = QwenGpuArena::EstimateMemoryUsage(config, max_context, policy);
  usage.temporary_scratch_bytes +=
      EstimateGpuSamplingWorkspaceBytes(config.vocab_size, max_context);
  // Reserve the bounded fallback for eight requests with eight rows each.
  // Large arenas reuse FFN scratch and normally retain fewer rows.
  const std::size_t rows = std::min<std::size_t>(max_context, 64);
  const std::size_t features =
      rows * QwenGpuArena::kMaxTargetLayerTaps * config.hidden_size;
  const std::size_t feature_rows =
      (features + config.vocab_size - 1) / config.vocab_size;
  usage.temporary_scratch_bytes +=
      std::max(rows, feature_rows) * config.vocab_size * sizeof(float);
  return usage;
}

std::size_t QwenGpuExecutor::SnapshotPayloadBytes(
    std::uint32_t valid_context) const {
  return arena_.SnapshotPayloadBytes(valid_context);
}

QwenGpuMemoryUsage QwenGpuExecutor::GetMemoryUsage() const {
  auto usage = arena_.GetMemoryUsage();
  usage.temporary_scratch_bytes += verification_logits_capacity_ *
                                   weights_.config.vocab_size * sizeof(float);
  usage.temporary_scratch_bytes += sampling_workspace_.SizeBytes();
  usage.temporary_scratch_bytes += vision_input_.Bytes();
  usage.temporary_scratch_bytes += glimmer_vision_input_.Bytes();
  // The NPU's copy of the weights lives with this session: a fit that leaves
  // it out gives the memory to another session twice.
  usage.request_state_bytes += NpuWeightCopyBytes();
  return usage;
}

std::size_t QwenGpuExecutor::NpuWeightCopyBytes() const noexcept {
  return (qw_npu_ ? qw_npu_->WeightCopyBytes() : 0) +
         (glimmer_npu_ ? glimmer_npu_->WeightCopyBytes() : 0);
}

void QwenGpuExecutor::Reset() noexcept {
  replaying_ssm_state_ = false;
  glimmer_ring_backup_valid_ = false;
  next_token_.reset();
  h_prompt_hidden_.clear();
  h_verification_hidden_.clear();
  h_verification_logits_.clear();
  h_last_hidden_.clear();
  last_verification_rows_ = 0;
  last_kept_.Clear();
  verification_kept_.Clear();
  last_hidden_offset_ = 0;
  prompt_pass_rows_ = 0;
  prompt_pass_first_ = 0;
  try {
    if (cpu_prefix_)
      cpu_prefix_->Reset();
    arena_.Reset();
    reset_failure_ = nullptr;
  } catch (...) {
    reset_failure_ = std::current_exception();
  }
  for (auto& g : graph_executors_)
    g.Reset();
}

// Snapshots and speculative rollback currently serialize GPU state only.
// Never resume a CPU prefix at the restored GPU position.
static void RequireGpuOnlyState(const std::shared_ptr<CpuPrefix>& cpu) {
  if (cpu)
    throw std::logic_error("CPU layers cannot save or restore GPU-only state");
}

std::optional<std::size_t> QwenGpuExecutor::LightSnapshotPayloadBytes(
    std::uint32_t valid_context) const {
  if (cpu_prefix_)
    return std::nullopt;
  return arena_.LightSnapshotPayloadBytes(valid_context);
}

std::unique_ptr<QwenGpuSnapshot> QwenGpuExecutor::SaveSnapshot(
    std::uint32_t valid_context, bool resident) {
  RequireGpuOnlyState(cpu_prefix_);
  CheckReset();
  if (standing_row_ != nullptr && standing_row_->position != valid_context)
    throw std::logic_error("the snapshot is not of the row it stands at");
  arena_.SettleRecurrentState(arena_.stream);
  auto snapshot = arena_.SaveSnapshot(
      valid_context,
      standing_row_ != nullptr ? standing_row_->conv.get() : nullptr,
      standing_row_ != nullptr ? standing_row_->recurrent.get() : nullptr,
      resident);
  snapshot->vision_layout_ = vision_input_.layout().Prefix(valid_context);
  return snapshot;
}

bool QwenGpuExecutor::ReservePromptCheckpoint() {
  const auto& config = weights_.config;
  const auto reserve = [](std::unique_ptr<void, HipFreeDeleter>& buffer,
                          std::size_t bytes) {
    if (buffer != nullptr || bytes == 0)
      return true;
    void* memory = nullptr;
    if (hipMalloc(&memory, bytes) != hipSuccess)
      return false;
    buffer.reset(memory);
    return true;
  };
  if (config.inkling2) {
    // INKLING2: the checkpoint is the local slots' rings plus the per-slot
    // conv state as of `position`. Full-slot rows are positional (read live at
    // save time).
    const auto& geometry = arena_.GetInkling2KvGeometry();
    // F16 ring halves: the loop's planes store __half, so the checkpoint
    // buffer matches them element for element (conv stays F32 below).
    return reserve(d_prompt_checkpoint_inkling_ring_,
                   geometry.local_plane_elements * 2 * sizeof(std::uint16_t)) &&
           reserve(d_prompt_checkpoint_inkling_conv_,
                   static_cast<std::size_t>(config.LoopSlotCount()) *
                       models::inkling2::ConvStateFloats(config) *
                       sizeof(float));
  }
  if (config.lfm2) {
    // LFM2: one slot per conv layer in the d_ssm_conv_state layout. No
    // recurrent buffer: ssm_state_size is 0, so the deltanet snapshot
    // payload is 0 bytes (the pass-end path already relies on this).
    return reserve(d_prompt_checkpoint_conv_,
                   static_cast<std::size_t>(config.SsmLayerCount()) *
                       config.Lfm2ConvStateFloats() * sizeof(float));
  }
  throw std::logic_error("this model saves rows of a pass by ArmPromptRows");
}

void QwenGpuExecutor::ArmPromptCheckpoint(std::uint32_t position) {
  RequireGpuOnlyState(cpu_prefix_);
  CheckReset();
  if (!ReservePromptCheckpoint())
    throw std::runtime_error("no memory for a prompt checkpoint");
  prompt_checkpoint_position_ = position;
  // A save whose walk never reached the armed position fails on this.
  prompt_checkpoint_inkling_captured_ = false;
  prompt_checkpoint_inkling_live_ring_ = false;
}

bool QwenGpuExecutor::PromptPassHolds(std::uint32_t begin, std::uint32_t end,
                                      std::uint32_t position) const noexcept {
  const auto& config = weights_.config;
  // Glimmer's rings end a pass with their last rows only, and its prompts are
  // no faster in one pass.
  if (position <= begin || position >= end || cpu_prefix_ || config.inkling2 ||
      config.lfm2 || config.llama || config.attention_only ||
      !vision_input_.layout().images.empty())
    return false;
  if (config.flint)
    return true;
  // A state stored narrower than the recurrence computes it would leave the
  // pass another one behind the row.
  return !policy_.UsesBf16RecurrentState() &&
         detail::ShouldUseSsmRowSplitRecurrence(
             IsDeltaNetRowSplitSupported(config.ssm_state_size,
                                         config.SsmValueSize()),
             arena_.d_ssm_kq_scales != nullptr &&
                 arena_.d_ssm_alpha_beta != nullptr);
}

void QwenGpuExecutor::DropPromptRows() noexcept {
  prompt_rows_.clear();
  standing_row_ = nullptr;
}

bool QwenGpuExecutor::ArmRecurrentRows(
    std::span<const std::uint32_t> positions) {
  const auto& config = weights_.config;
  const std::size_t layers =
      config.num_layers - config.FullAttentionLayerCount();
  const auto allocate = [](std::size_t bytes) {
    void* memory = nullptr;
    return std::unique_ptr<void, HipFreeDeleter>(
        hipMalloc(&memory, bytes) == hipSuccess ? memory : nullptr);
  };
  for (const std::uint32_t position : positions) {
    PromptRow row{
        .position = position,
        .conv = allocate(layers * config.SsmQkvSize() * config.ssm_conv_kernel *
                         sizeof(float)),
        .recurrent = allocate(
            layers * config.ssm_time_step_rank * config.ssm_state_size *
            config.SsmValueSize() *
            QwenRecurrentStateElementBytes(policy_.recurrent_state_storage))};
    if (!row.conv || !row.recurrent) {
      prompt_rows_.clear();
      return false;
    }
    prompt_rows_.push_back(std::move(row));
  }
  return true;
}

bool QwenGpuExecutor::ArmPromptRows(std::span<const std::uint32_t> positions) {
  DropPromptRows();
  // Flint's attention rows stay where the pass writes them.
  return positions.empty() || weights_.config.flint ||
         ArmRecurrentRows(positions);
}

void QwenGpuExecutor::MaterializePromptRowLogits(std::size_t row) {
  if (weights_.config.flint) {
    MaterializeFlintRowLogits(row);
  } else {
    // The slot holds this row from now on, not the one of the last step.
    last_kept_.Clear();
    LaunchPromptRowHead(PromptPassRowDevice(row));
    HIP_CHECK(hipStreamSynchronize(arena_.stream));
  }
}

const float* QwenGpuExecutor::PromptPassRowDevice(std::size_t row) const {
  const auto place =
      detail::PromptPassRowPlaceOf(row, prompt_pass_rows_, prompt_pass_first_);
  const std::size_t hidden_size = weights_.config.hidden_size;
  if (place.half == 0) {
    if (d_pair_rows_[0] == nullptr)
      throw std::logic_error("the pair's own rows are gone");
    return static_cast<const float*>(d_pair_rows_[0].get()) +
           place.row * hidden_size;
  }
  return arena_.d_hidden + place.row * hidden_size;
}

void QwenGpuExecutor::StandAtPromptRow(std::uint32_t begin,
                                       std::uint32_t position) {
  RequireGpuOnlyState(cpu_prefix_);
  if (!prompt_rows_.empty()) {
    const auto row =
        std::ranges::find(prompt_rows_, position, &PromptRow::position);
    if (row == prompt_rows_.end())
      throw std::logic_error("the prompt pass kept no state at this row");
    standing_row_ = &*row;
  }
  MaterializePromptRowLogits(position - 1 - begin);
}

void QwenGpuExecutor::LeavePromptRows(std::size_t rows) {
  standing_row_ = nullptr;
  // The first decode step samples from the logits the device holds.
  MaterializePromptRowLogits(rows - 1);
}

std::unique_ptr<QwenGpuSnapshot> QwenGpuExecutor::SavePromptCheckpoint() {
  RequireGpuOnlyState(cpu_prefix_);
  CheckReset();
  if (weights_.config.inkling2) {
    if (!prompt_checkpoint_inkling_captured_) {
      throw std::logic_error(
          "inkling2 prompt checkpoint was never captured at its position");
    }
    return arena_.SaveSnapshot(prompt_checkpoint_position_,
                               prompt_checkpoint_inkling_live_ring_
                                   ? nullptr
                                   : d_prompt_checkpoint_inkling_ring_.get(),
                               d_prompt_checkpoint_inkling_conv_.get());
  }
  return arena_.SaveSnapshot(prompt_checkpoint_position_,
                             d_prompt_checkpoint_conv_.get());
}

void QwenGpuExecutor::ConfigureVision(
    std::shared_ptr<const models::qwen::vision::Prompt> prompt,
    std::shared_ptr<models::qwen::vision::Encoder> encoder) {
  CheckReset();
  const auto* previous = vision_input_.rope();
  if (prompt)
    prompt->rope.Validate(arena_.GetMaxContext());
  vision_input_.Configure(std::move(prompt), std::move(encoder), arena_.stream);
  if (previous != vision_input_.rope())
    for (auto& g : graph_executors_)
      g.Reset();
}

void QwenGpuExecutor::ConfigureGlimmerVision(
    std::shared_ptr<const models::glimmer::vision::Prompt> prompt,
    std::shared_ptr<models::glimmer::vision::Encoder> encoder) {
  CheckReset();
  glimmer_vision_input_.Configure(std::move(prompt), std::move(encoder));
}

void QwenGpuExecutor::RestoreSnapshot(const QwenGpuSnapshot& snapshot) {
  if (snapshot.Resident() && !HoldsSnapshotRows(snapshot))
    throw std::runtime_error("Qwen snapshot rows are no longer resident");
  RequireGpuOnlyState(cpu_prefix_);
  CheckReset();
  replaying_ssm_state_ = false;
  glimmer_ring_backup_valid_ = false;
  next_token_.reset();
  h_prompt_hidden_.clear();
  h_verification_hidden_.clear();
  h_verification_logits_.clear();
  h_last_hidden_.clear();
  last_verification_rows_ = 0;
  last_kept_.Clear();
  verification_kept_.Clear();
  last_hidden_offset_ = 0;
  prompt_pass_rows_ = 0;
  prompt_pass_first_ = 0;
  arena_.RestoreSnapshot(snapshot);
  vision_input_.RestoreLayout(snapshot.vision_layout_, arena_.stream);
  for (auto& g : graph_executors_)
    g.Reset();
}

void QwenGpuExecutor::RestoreCompactSnapshot(
    std::span<const std::uint8_t> payload,
    std::uint32_t expected_valid_context) {
  RequireGpuOnlyState(cpu_prefix_);
  CheckReset();
  replaying_ssm_state_ = false;
  glimmer_ring_backup_valid_ = false;
  next_token_.reset();
  h_prompt_hidden_.clear();
  h_verification_hidden_.clear();
  h_verification_logits_.clear();
  h_last_hidden_.clear();
  last_verification_rows_ = 0;
  last_kept_.Clear();
  verification_kept_.Clear();
  last_hidden_offset_ = 0;
  prompt_pass_rows_ = 0;
  prompt_pass_first_ = 0;
  arena_.RestoreCompactSnapshot(payload, expected_valid_context);
  vision_input_.RestoreLayout(QwenGpuSnapshot::ReadRopeLayout(payload),
                              arena_.stream);
  for (auto& g : graph_executors_)
    g.Reset();
}

void QwenGpuExecutor::SaveState(std::uint32_t valid_context) {
  RequireGpuOnlyState(cpu_prefix_);
  CheckReset();
  replaying_ssm_state_ = false;
  arena_.SaveState(valid_context);
  if (arena_.BeginSsmReplayCapture()) {
    for (auto& g : graph_executors_)
      g.Reset();
  }
  // Neither QwenGpuArena::SaveState nor RestoreState touches
  // the loop caches (ssm_replay.cpp has no inkling2 branch; the SSM pair
  // totals are zero-sized for loop configs). The verify rows advance
  // d_inkling_conv in place, so pin a copy here; RestoreState puts it back.
  // The KV planes are positional and need no rollback: accepted positions
  // reuse the rows in place and later positions overwrite rejected rows
  // before reading them.
  if (weights_.config.inkling2 && arena_.d_inkling_conv != nullptr) {
    const std::size_t conv_floats =
        static_cast<std::size_t>(weights_.config.LoopSlotCount()) *
        models::inkling2::ConvStateFloats(weights_.config);
    if (d_inkling_saved_conv_ == nullptr) {
      float* saved = nullptr;
      HIP_CHECK(hipMalloc(&saved, conv_floats * sizeof(float)));
      d_inkling_saved_conv_.reset(saved);
      inkling_saved_conv_floats_ = conv_floats;
    }
    HIP_CHECK(hipMemcpyAsync(d_inkling_saved_conv_.get(), arena_.d_inkling_conv,
                             inkling_saved_conv_floats_ * sizeof(float),
                             hipMemcpyDeviceToDevice, arena_.stream));
  }
}

void QwenGpuExecutor::RestoreState() {
  RequireGpuOnlyState(cpu_prefix_);
  CheckReset();
  if (arena_.IsSsmReplayCaptureActive())
    arena_.DisableSsmReplayCapture();
  arena_.RestoreState();
  if (weights_.config.inkling2 && d_inkling_saved_conv_ != nullptr &&
      arena_.d_inkling_conv != nullptr) {
    HIP_CHECK(hipMemcpyAsync(arena_.d_inkling_conv, d_inkling_saved_conv_.get(),
                             inkling_saved_conv_floats_ * sizeof(float),
                             hipMemcpyDeviceToDevice, arena_.stream));
  }
  replaying_ssm_state_ = true;
}

void QwenGpuExecutor::FinishVerification() {
  CheckReset();
  arena_.DisableSsmReplayCapture();
}

bool QwenGpuExecutor::LogsRecurrence(std::uint32_t rows, hipStream_t stream) {
  if (arena_.PrepareRecurrentLog()) {
    for (auto& g : graph_executors_)
      g.Reset();
  }
  // The stage snapshots look at the launches apart.
  if (!cpu_prefix_ && !detail::VerifyDebugEnabled() &&
      arena_.CanLogRecurrence(rows)) {
    return true;
  }
  arena_.SettleRecurrentState(stream);
  return false;
}

void QwenGpuExecutor::ReplaySsmState(std::uint32_t position,
                                     std::uint32_t count) {
  const auto& config = weights_.config;
  auto scratch = arena_.GetScratchView();
  arena_.SettleRecurrentState(arena_.stream);
  // The replay is one pass: it reads the restored (pinned) state and leaves it
  // intact for a second RestoreState.
  const auto recurrent_state = arena_.BeginRecurrentWrite();
  for (std::uint32_t layer_idx = 0; layer_idx < config.num_layers;
       ++layer_idx) {
    const auto& layer = weights_.layers[layer_idx];
    if (layer.is_full_attention) {
      continue;
    }

    // Layers have independent recorded inputs and recurrent state. Replay each
    // layer's committed rows together, splitting only at ring/scratch bounds;
    // a layer's later splits continue from what its first launch wrote.
    auto layer_state = recurrent_state;
    for (std::uint32_t offset = 0; offset < count;) {
      const auto start = position + offset;
      const auto until_wrap = static_cast<std::uint32_t>(
          kSsmReplayCapacity - (start % kSsmReplayCapacity));
      const auto rows =
          std::min({count - offset, until_wrap, arena_.GetMaxBatch()});
      LaunchSSMConvRecurrenceRows(
          arena_.GetReplayQkv(layer_idx, start),
          static_cast<const float*>(layer.ssm_conv1d.data), layer_state,
          scratch.ssm.conv_out.data(), arena_.GetReplayAlpha(layer_idx, start),
          arena_.GetReplayBeta(layer_idx, start),
          static_cast<const float*>(layer.ssm_a.data),
          static_cast<const float*>(layer.ssm_dt.data), nullptr, nullptr,
          nullptr, config.SsmLayerIndex(layer_idx), config.SsmQkvSize(),
          config.ssm_group_count, config.ssm_time_step_rank,
          config.ssm_state_size, config.SsmValueSize(), rows,
          config.ssm_time_step_rank, config.ssm_inner_size, arena_.stream, {},
          arena_.GetRecurrentStateStorage());
      layer_state = layer_state.Continued();
      offset += rows;
    }
  }
}

bool QwenGpuExecutor::WantsTwoStageHead() const noexcept {
  // The stage snapshots of a debug run read whole rows.
  return two_stage_ != nullptr && head_slack_.has_value() &&
         !detail::VerifyDebugEnabled();
}

bool QwenGpuExecutor::RunTwoStageHead(std::span<const HeadPart> parts,
                                      bool verify, const float* inputs,
                                      std::span<tokenization::TokenId> tokens,
                                      hipStream_t stream, std::size_t longest) {
  std::vector<detail::QwenTwoStageHead::Part> kept;
  kept.reserve(parts.size());
  float slack = 0;
  for (const auto& part : parts) {
    auto& executor = *part.executor;
    if (!executor.WantsTwoStageHead())
      return false;
    slack = std::max(slack, *executor.head_slack_);
    kept.push_back({part.rows, verify ? &executor.verification_kept_
                                      : &executor.last_kept_});
  }
  return !kept.empty() && parts.front().executor->two_stage_->Run(
                              inputs, slack, kept, tokens, stream, longest);
}

std::optional<tokenization::TokenId> QwenGpuExecutor::SampleKeptRow(
    const detail::KeptHeadRows& kept, std::size_t row,
    sampling::SamplerState& sampler) {
  // With a word ban a draw is made without it and repeated when it hits a
  // banned token: keep that order of draws.
  std::optional<tokenization::TokenId> token;
  if (kept.Row(row).complete && !(sampler.config().uses_random_sampling() &&
                                  sampler.ReasoningBanActive())) {
    const auto view = kept.Row(row).View();
    if (!sampler.config().uses_random_sampling() ||
        sampler.NeedsConstraintMask()) {
      token = sampler.Sample(view);
    } else if (const auto odds = detail::KeptOdds(view, sampler)) {
      token = detail::DrawOnce(
          sampler, [&](std::uint64_t* state) { return odds->Sample(state); });
    }
  }
  if (!token)
    two_stage_->CountUndecided();
  return token;
}

float* QwenGpuExecutor::LastLogits() {
  return weights_.config.inkling2
             ? arena_.GetInkling2Scratch().logits
             : arena_.GetScratchView().decode.logits.data();
}

void QwenGpuExecutor::CompleteLastRow() {
  if (!last_kept_.Has(0))
    return;
  two_stage_->Whole(last_kept_.Input(0).data(), LastLogits(), arena_.stream);
  last_kept_.MarkWhole(0);
}

void QwenGpuExecutor::CompleteVerificationRow(std::size_t row) {
  if (!verification_kept_.Has(row))
    return;
  const auto& config = weights_.config;
  float* const logits = d_verification_logits_ + row * config.vocab_size;
  two_stage_->Whole(verification_kept_.Input(row).data(), logits,
                    arena_.stream);
  if (config.inkling2 && config.vocab_size_unpadded != 0)
    FillLogitsTail(logits, 1, config.vocab_size_unpadded, config.vocab_size,
                   arena_.stream);
  verification_kept_.MarkWhole(row);
}

std::span<const float> QwenGpuExecutor::LastHeadInput() const {
  return last_kept_.Has(0) ? last_kept_.Input(0) : std::span<const float>{};
}

std::span<const float> QwenGpuExecutor::VerificationHeadInput(
    std::size_t row) const {
  return verification_kept_.Has(row) ? verification_kept_.Input(row)
                                     : std::span<const float>{};
}

std::vector<float> QwenGpuExecutor::LogitsFromHeadInput(
    std::span<const float> input) const {
  if (two_stage_ == nullptr)
    throw std::logic_error("no two-stage head computed this row");
  std::vector<float> logits(weights_.config.vocab_size);
  two_stage_->Whole(input, logits, arena_.stream);
  return logits;
}

std::span<const float> QwenGpuExecutor::CopyLastLogits() {
  CheckReset();
  CompleteLastRow();
  // INKLING2: the loop step and the prompt pass write their last-row logits
  // (unpadded width, softcapped) into the Inkling scratch, never into the
  // shared decode slot. Read those; the padded tail is -inf so no sampler or
  // mask can pick a padding id.
  if (weights_.config.inkling2) {
    const std::size_t unpadded = weights_.config.vocab_size_unpadded != 0
                                     ? weights_.config.vocab_size_unpadded
                                     : weights_.config.vocab_size;
    HIP_CHECK(hipMemcpyAsync(
        h_logits_.data(), arena_.GetInkling2Scratch().logits,
        unpadded * sizeof(float), hipMemcpyDeviceToHost, arena_.stream));
    HIP_CHECK(hipStreamSynchronize(arena_.stream));
    std::fill(h_logits_.begin() + static_cast<std::ptrdiff_t>(unpadded),
              h_logits_.end(), -std::numeric_limits<float>::infinity());
    return h_logits_;
  }
  auto scratch = arena_.GetScratchView();
  HIP_CHECK(hipMemcpyAsync(h_logits_.data(), scratch.decode.logits.data(),
                           h_logits_.size() * sizeof(float),
                           hipMemcpyDeviceToHost, arena_.stream));
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  return h_logits_;
}

tokenization::TokenId QwenGpuExecutor::SampleLastLogits(
    sampling::SamplerState& sampler) {
  CheckReset();
  if (last_kept_.Has(0)) {
    if (const auto token = SampleKeptRow(last_kept_, 0, sampler))
      return *token;
    CompleteLastRow();
  }
  if (sampler.NeedsConstraintMask())
    return sampler.Sample(CopyLastLogits());
  auto parameters = PrepareGpuSamplingParameters(sampler);
  if (sampler.config().uses_random_sampling()) {
    parameters.uniform = sampler.Uniform();
  }

  auto scratch = arena_.GetScratchView();
  auto* const d_out_token = scratch.decode.sampled_token.data();
  // INKLING2: the loop step and the prompt pass write their last-row logits
  // (unpadded width) into the Inkling scratch and never into the shared
  // decode slot, so sampling the slot gave prompt-independent tokens at
  // temperature > 0. Copy them in, with a -inf tail over the padded ids
  // (the sampling workspace is sized for the padded vocabulary).
  if (weights_.config.inkling2) {
    const std::size_t padded = weights_.config.vocab_size;
    const std::size_t unpadded = weights_.config.vocab_size_unpadded != 0
                                     ? weights_.config.vocab_size_unpadded
                                     : padded;
    HIP_CHECK(hipMemcpyAsync(
        scratch.decode.logits.data(), arena_.GetInkling2Scratch().logits,
        unpadded * sizeof(float), hipMemcpyDeviceToDevice, arena_.stream));
    if (padded > unpadded) {
      static const std::vector<float> kNegInfTail(
          4096, -std::numeric_limits<float>::infinity());
      for (std::size_t at = unpadded; at < padded;) {
        const std::size_t count = std::min(kNegInfTail.size(), padded - at);
        HIP_CHECK(hipMemcpyAsync(scratch.decode.logits.data() + at,
                                 kNegInfTail.data(), count * sizeof(float),
                                 hipMemcpyHostToDevice, arena_.stream));
        at += count;
      }
    }
  }
  LaunchGPUSampling(scratch.decode.logits.data(), d_out_token,
                    weights_.config.vocab_size, parameters,
                    sampler.penalties().data(), sampler.penalties().size(),
                    &sampling_workspace_, arena_.stream);

  tokenization::TokenId token = 0;
  HIP_CHECK(hipMemcpyAsync(&token, d_out_token, sizeof(token),
                           hipMemcpyDeviceToHost, arena_.stream));
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  token = CheckedSampleToken(token, weights_.config.vocab_size);
  // A banned device draw is redrawn host-side with the ban masked (rejection
  // sampling: exact). One lookup on the raw draw; unbanned steps stop here.
  if (sampler.IsBanned(token))
    return sampler.Sample(CopyLastLogits());
  return token;
}

tokenization::TokenId QwenGpuExecutor::SampleCachedLogits(
    std::span<const float> logits, sampling::SamplerState& sampler) {
  CheckReset();
  if (logits.size() != weights_.config.vocab_size)
    throw std::invalid_argument(
        "cached Qwen frontier has the wrong vocabulary");
  if (sampler.NeedsConstraintMask())
    return sampler.Sample(logits);
  last_kept_.Clear();
  auto scratch = arena_.GetScratchView();
  if (weights_.config.inkling2) {
    // INKLING2: SampleLastLogits reads the Inkling scratch (unpadded width).
    const std::size_t unpadded = weights_.config.vocab_size_unpadded != 0
                                     ? weights_.config.vocab_size_unpadded
                                     : weights_.config.vocab_size;
    HIP_CHECK(hipMemcpyAsync(arena_.GetInkling2Scratch().logits, logits.data(),
                             unpadded * sizeof(float), hipMemcpyHostToDevice,
                             arena_.stream));
    return SampleLastLogits(sampler);
  }
  HIP_CHECK(hipMemcpyAsync(scratch.decode.logits.data(), logits.data(),
                           logits.size_bytes(), hipMemcpyHostToDevice,
                           arena_.stream));
  return SampleLastLogits(sampler);
}

GpuSamplingParameters QwenGpuExecutor::PrepareGpuSamplingParameters(
    const sampling::SamplerState& sampler) {
  const auto& config = sampler.config();

  return GpuSamplingParameters{
      .temperature = config.temperature,
      .top_k = config.top_k,
      .top_p = config.top_p,
      .min_p = config.min_p,
      .min_keep = config.min_keep,
      .repeat_penalty = config.repeat_penalty,
      .frequency_penalty = config.frequency_penalty,
      .presence_penalty = config.presence_penalty,
  };
}

tokenization::TokenId QwenGpuExecutor::SampleVerificationLogits(
    std::size_t row, sampling::SamplerState& sampler) {
  CheckReset();
  if (row >= last_verification_rows_ || d_verification_logits_ == nullptr) {
    throw std::out_of_range("Qwen verification logit row is unavailable");
  }
  if (verification_kept_.Has(row)) {
    if (const auto token = SampleKeptRow(verification_kept_, row, sampler))
      return *token;
    CompleteVerificationRow(row);
  }
  if (sampler.NeedsConstraintMask())
    return sampler.Sample(CopyVerificationLogits(row));
  auto parameters = PrepareGpuSamplingParameters(sampler);
  if (sampler.config().uses_random_sampling()) {
    parameters.uniform = sampler.Uniform();
  }
  auto scratch = arena_.GetScratchView();
  auto* const d_out_token = scratch.decode.sampled_token.data();
  LaunchGPUSampling(d_verification_logits_ + (row * weights_.config.vocab_size),
                    d_out_token, weights_.config.vocab_size, parameters,
                    sampler.penalties().data(), sampler.penalties().size(),
                    &sampling_workspace_, arena_.stream);

  tokenization::TokenId token = 0;
  HIP_CHECK(hipMemcpyAsync(&token, d_out_token, sizeof(token),
                           hipMemcpyDeviceToHost, arena_.stream));
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  token = CheckedSampleToken(token, weights_.config.vocab_size);
  // Same divert as the last-logits path, from this verification row.
  if (sampler.IsBanned(token))
    return sampler.Sample(CopyVerificationLogits(row));
  return token;
}

QwenSampledVerificationResult QwenGpuExecutor::VerifySampledToken(
    std::size_t row, tokenization::TokenId draft_token,
    std::span<const tokenization::TokenId> draft_candidate_ids,
    std::span<const float> draft_candidate_probabilities,
    double draft_token_probability, sampling::SamplerState& sampler) {
  CheckReset();
  if (row >= last_verification_rows_ || d_verification_logits_ == nullptr) {
    throw std::out_of_range("Qwen verification logit row is unavailable");
  }
  if (draft_candidate_ids.empty() ||
      draft_candidate_ids.size() != draft_candidate_probabilities.size() ||
      !std::isfinite(draft_token_probability) ||
      draft_token_probability <= 0.0 || draft_token_probability > 1.0) {
    throw std::invalid_argument(
        "Qwen sampled verification proposal is malformed");
  }

  const auto decide = [&](const sampling::SamplingDistribution& target)
      -> QwenSampledVerificationResult {
    if (sampler.Uniform() * draft_token_probability <
        target.probability(draft_token)) {
      sampler.Accept(draft_token);
      return {.token = draft_token, .accepted = true};
    }
    return {.token = target.SampleResidual(draft_candidate_ids,
                                           draft_candidate_probabilities,
                                           sampler.mutable_rng_state()),
            .accepted = false};
  };
  // The top of the row decides nearly always; see SampleKeptRow for the ban.
  if (verification_kept_.Has(row)) {
    // A forced token takes no draw on the whole row's path: not here either.
    if (verification_kept_.Row(row).complete && !sampler.ReasoningBanActive() &&
        !sampler.ForcedToken() && sampler.NeedsConstraintMask()) {
      // Under a grammar the whole row is judged on the host as well.
      if (const auto target =
              sampler.Distribution(verification_kept_.Row(row).View()))
        return decide(*target);
    } else if (verification_kept_.Row(row).complete &&
               !sampler.ReasoningBanActive() &&
               !sampler.NeedsConstraintMask()) {
      if (const auto target =
              detail::KeptOdds(verification_kept_.Row(row).View(), sampler)) {
        if (sampler.Uniform() * draft_token_probability <
            target->probability(draft_token)) {
          sampler.Accept(draft_token);
          return {.token = draft_token, .accepted = true};
        }
        const auto token = detail::DrawOnce(sampler, [&](std::uint64_t* state) {
          return target->SampleResidual(draft_candidate_ids,
                                        draft_candidate_probabilities, state);
        });
        return {.token = token, .accepted = false};
      }
    }
    two_stage_->CountUndecided();
    CompleteVerificationRow(row);
  }
  // A banned draft takes the host branch: the masked distribution rejects it
  // (probability zero) and draws the residual masked. An accepted device
  // token is the pre-checked draft, so only a rejected residual needs a
  // post-check below.
  if (sampler.NeedsConstraintMask() || sampler.IsBanned(draft_token))
    return decide(sampler.Distribution(CopyVerificationLogits(row)));

  auto parameters = PrepareGpuSamplingParameters(sampler);
  const double acceptance_uniform = sampler.Uniform();
  const std::uint64_t residual_rng_checkpoint = sampler.rng_state();
  const double residual_uniform = sampler.Uniform();

  auto scratch = arena_.GetScratchView();
  auto* const d_out_token = scratch.decode.sampled_token.data();
  LaunchGPUSpeculativeSampling(
      d_verification_logits_ + (row * weights_.config.vocab_size), d_out_token,
      sampling_workspace_.speculative_accepted, weights_.config.vocab_size,
      parameters, draft_token, static_cast<float>(draft_token_probability),
      draft_candidate_ids.data(), draft_candidate_probabilities.data(),
      draft_candidate_ids.size(), acceptance_uniform, residual_uniform,
      sampler.penalties().data(), sampler.penalties().size(),
      &sampling_workspace_, arena_.stream);

  QwenSampledVerificationResult result;
  std::uint32_t accepted = 0;
  HIP_CHECK(hipMemcpyAsync(&result.token, d_out_token, sizeof(result.token),
                           hipMemcpyDeviceToHost, arena_.stream));
  HIP_CHECK(hipMemcpyAsync(&accepted, sampling_workspace_.speculative_accepted,
                           sizeof(accepted), hipMemcpyDeviceToHost,
                           arena_.stream));
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  if (result.token >= weights_.config.vocab_size || accepted > 1)
    throw std::runtime_error(
        "target logit distribution contains no finite values");
  result.accepted = accepted != 0U;
  if (result.accepted) {
    // Lossless rejection sampling consumes a residual draw only when the
    // proposal is rejected. The GPU receives it eagerly so acceptance remains
    // a single synchronization, then restores the exact host RNG state here.
    sampler.SetRngState(residual_rng_checkpoint);
    sampler.Accept(draft_token);
  } else if (sampler.IsBanned(result.token)) {
    // The device drew its residual ban-blind; redraw masked host-side.
    // Nothing was accepted, so the host draw starts clean.
    const auto target = sampler.Distribution(CopyVerificationLogits(row));
    result.token = target.SampleResidual(draft_candidate_ids,
                                         draft_candidate_probabilities,
                                         sampler.mutable_rng_state());
  }
  return result;
}

std::span<const float> QwenGpuExecutor::CopyVerificationLogits(
    std::size_t row) {
  CheckReset();
  if (row >= last_verification_rows_ || d_verification_logits_ == nullptr) {
    throw std::out_of_range("Qwen verification logit row is unavailable");
  }
  CompleteVerificationRow(row);
  HIP_CHECK(hipMemcpyAsync(
      h_logits_.data(),
      d_verification_logits_ + (row * weights_.config.vocab_size),
      h_logits_.size() * sizeof(float), hipMemcpyDeviceToHost, arena_.stream));
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  return h_logits_;
}

void QwenGpuExecutor::SetPromptHiddenCapture(
    bool enabled, std::span<const std::uint32_t> target_layer_ids,
    std::uint32_t first_row) {
  capture_prompt_hidden_ = enabled;
  prompt_hidden_first_row_ = enabled ? first_row : 0;
  h_prompt_hidden_.clear();
  h_verification_hidden_.clear();
  h_verification_logits_.clear();
  arena_.SetTargetLayerCapture(enabled ? target_layer_ids
                                       : std::span<const std::uint32_t>{});
}

std::size_t QwenGpuExecutor::PromptHiddenBytes(
    const core::ModelConfig& config, std::uint32_t max_context,
    const QwenExecutionPolicy& policy, std::size_t layers) {
  return std::size_t{QwenGpuArena::PromptRows(config, max_context, policy)} *
         layers * config.hidden_size * sizeof(float);
}

bool QwenGpuExecutor::ReserveDraftMemory(std::size_t layers) {
  try {
    h_prompt_hidden_.reserve_exactly(std::size_t{GetMaxPromptBatch()} * layers *
                                     weights_.config.hidden_size);
    EnsureVerificationLogits(MaxVerificationRows());
    return true;
  } catch (const std::exception&) {
    (void)hipGetLastError();  // answered here, not an error of a launch
    return false;
  }
}

bool QwenGpuExecutor::ReserveCheckMemory() {
  try {
    arena_.ReserveSsmReplayLog();
    if (VerifiesRowsInOnePass())
      EnsureVerificationLogits(MaxVerificationRows());
    return true;
  } catch (const std::exception&) {
    (void)hipGetLastError();  // answered here, not an error of a launch
    return false;
  }
}

std::span<const float> QwenGpuExecutor::CopyLastHidden() {
  CheckReset();
  const std::size_t hidden_size = weights_.config.hidden_size;
  const std::size_t target_layer_count = arena_.GetTargetLayerCapture().size();
  if (target_layer_count > 0) {
    h_last_hidden_.resize(target_layer_count * hidden_size);
    HIP_CHECK(hipMemcpyAsync(h_last_hidden_.data(),
                             arena_.d_target_layer_features,
                             h_last_hidden_.size() * sizeof(float),
                             hipMemcpyDeviceToHost, arena_.stream));
  } else {
    h_last_hidden_.resize(hidden_size);
    auto scratch = arena_.GetScratchView(arena_.GetMaxBatch());
    HIP_CHECK(hipMemcpyAsync(h_last_hidden_.data(),
                             scratch.decode.hidden.data() + last_hidden_offset_,
                             hidden_size * sizeof(float), hipMemcpyDeviceToHost,
                             arena_.stream));
  }
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  return h_last_hidden_;
}

std::span<const float> QwenGpuExecutor::CopyLastNormalizedHidden() {
  CheckReset();
  if (!arena_.GetTargetLayerCapture().empty())
    throw std::logic_error(
        "Reply hidden rows require layer capture to be off.");
  const auto width = weights_.config.hidden_size;
  // ForwardToken writes the final RMSNorm here before the output head.
  const auto scratch = arena_.GetScratchView();
  const auto* row = scratch.decode.normed.data();
  h_last_hidden_.resize(width);
  HIP_CHECK(hipMemcpyAsync(h_last_hidden_.data(), row, width * sizeof(float),
                           hipMemcpyDeviceToHost, arena_.stream));
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  return h_last_hidden_;
}

void QwenGpuExecutor::ClearVerifyDebug() {
  arena_.ClearVerifyDebug();
}

const std::vector<detail::VerifyDebugStage>& QwenGpuExecutor::GetVerifyDebug()
    const noexcept {
  return arena_.GetVerifyDebug();
}

std::vector<tokenization::TokenId> QwenGpuExecutor::Generate(
    std::span<const tokenization::TokenId> prompt_tokens,
    const models::GenerationOptions& options,
    const std::function<bool(tokenization::TokenId, std::string_view)>&
        on_token) {
  next_token_.reset();
  Reset();
  return GenerateFromPrefix(prompt_tokens, 0, options, on_token);
}

std::vector<tokenization::TokenId> QwenGpuExecutor::GenerateFromPrefix(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::size_t cached_prefix_tokens, const models::GenerationOptions& options,
    const std::function<bool(tokenization::TokenId, std::string_view)>&
        on_token) {
  CheckReset();
  std::vector<tokenization::TokenId> output_tokens;
  if (prompt_tokens.empty()) {
    return output_tokens;
  }
  if (cached_prefix_tokens > prompt_tokens.size()) {
    throw std::invalid_argument(
        "cached Qwen prefix exceeds the rendered prompt");
  }

  tokenization::TokenId next_token = 0;
  if (cached_prefix_tokens < prompt_tokens.size()) {
    next_token =
        ForwardPromptBatch(prompt_tokens.subspan(cached_prefix_tokens),
                           static_cast<std::uint32_t>(cached_prefix_tokens));
  } else if (next_token_.has_value()) {
    next_token = *next_token_;
  } else {
    throw std::logic_error("Qwen retained prefix has no next-token frontier");
  }

  std::size_t cur_pos = prompt_tokens.size();
  sampling::SamplerState sampler(options.sampling, prompt_tokens);
  if (!options.sampling.can_use_unmodified_argmax() ||
      sampler.ForcedToken().has_value()) {
    next_token = SampleLastLogits(sampler);
  } else if (sampler.IsBanned(next_token)) {
    // The device argmax is banned: select host-side from this row instead of
    // resampling on device, which would draw the banned token again.
    next_token = sampler.Sample(CopyLastLogits());
  }

  // 2. Auto-regressive decode generation loop
  while (output_tokens.size() < options.max_new_tokens) {
    const bool stop = tokenizer_ != nullptr
                          ? tokenizer_->IsStopToken(next_token)
                          : (model_->GetLlamaTokenizer() != nullptr &&
                             model_->GetLlamaTokenizer()->IsStop(
                                 static_cast<std::int32_t>(next_token)));
    if (stop) {
      break;
    }

    output_tokens.push_back(next_token);
    sampler.Accept(next_token);
    if (on_token) {
      const auto piece = tokenizer_ != nullptr
                             ? tokenizer_->DecodeToken(next_token)
                             : model_->GetLlamaTokenizer()->TokenText(
                                   static_cast<std::int32_t>(next_token));
      if (!on_token(next_token, piece)) {
        break;
      }
    }

    next_token = ForwardToken(next_token, static_cast<std::uint32_t>(cur_pos));
    if (!options.sampling.can_use_unmodified_argmax() ||
        sampler.ForcedToken().has_value()) {
      next_token = SampleLastLogits(sampler);
    } else if (sampler.IsBanned(next_token)) {
      // Same divert as the first token: a banned device argmax falls back to
      // a masked host selection from this row.
      next_token = sampler.Sample(CopyLastLogits());
    }
    ++cur_pos;
  }

  next_token_ = next_token;
  return output_tokens;
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
