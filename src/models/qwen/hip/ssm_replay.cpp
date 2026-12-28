#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include "src/core/hip/hip_utils.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/ops/recurrent_rows.hpp"
#include "src/models/qwen/hip/ops/ssm.hpp"

namespace superroc::hip {

// The second buffer of the rollback pair; it holds only recurrent layers in
// the same order as the first.
void QwenGpuArena::AllocateRecurrentSnapshot() {
  const std::size_t recurrent_layers = config_.SsmLayerCount();
  const std::size_t total_conv =
      recurrent_layers * config_.SsmQkvSize() * config_.ssm_conv_kernel;
  const std::size_t total_deltanet =
      recurrent_layers * config_.ssm_time_step_rank * config_.ssm_state_size *
      config_.SsmValueSize();
  // pure-attention configs (llama) have no recurrent state to
  // snapshot; hipMalloc(0) may hand back a null pointer and would otherwise
  // re-run (and leak the pair bookkeeping) on every SaveState.
  if (total_conv == 0 && total_deltanet == 0) {
    return;
  }
  // A zero-size deltanet (LFM2: conv state only) leaves its pointer null
  // after a successful hipMalloc; that alone must not re-allocate (and
  // leak) the conv buffer on every SaveState.
  if (d_ssm_conv_buffers_[1] != nullptr &&
      (d_ssm_deltanet_buffers_[1] != nullptr || total_deltanet == 0)) {
    return;
  }

  // Publish the pair only once both allocations exist: a pin over a half
  // allocated pair would divert the next pass into a null buffer.
  float* conv = nullptr;
  void* deltanet = nullptr;
  HIP_CHECK(hipMalloc(&conv, total_conv * sizeof(float)));
  const hipError_t status = hipMalloc(
      &deltanet, total_deltanet * QwenRecurrentStateElementBytes(
                                      policy_.recurrent_state_storage));
  if (status != hipSuccess) {
    LogCleanupError(hipFree(conv));
    HIP_CHECK(status);
  }
  d_ssm_conv_buffers_[1] = conv;
  d_ssm_deltanet_buffers_[1] = deltanet;
}

void QwenGpuArena::SyncLivePointers() noexcept {
  d_ssm_conv_state = d_ssm_conv_buffers_[live_recurrent_];
  d_ssm_deltanet_state = d_ssm_deltanet_buffers_[live_recurrent_];
}

void QwenGpuArena::SaveState(std::uint32_t valid_context) {
  if (valid_context > max_context_) {
    throw std::length_error("saved GPU state exceeds the context length");
  }
  AllocateRecurrentSnapshot();

  // LFM2: the short-conv state is updated in place through
  // d_ssm_conv_state, unlike the DeltaNet kernels that read a separate
  // conv_in. Seed the diverted buffer with the live conv state so the
  // first verification pass reads the saved columns; RestoreState then
  // flips back to the untouched live buffer.
  if (config_.lfm2 && d_ssm_conv_buffers_[0] != nullptr &&
      d_ssm_conv_buffers_[1] != nullptr) {
    const std::size_t total_conv =
        static_cast<std::size_t>(config_.SsmLayerCount()) *
        config_.SsmQkvSize() * config_.ssm_conv_kernel;
    if (total_conv != 0) {
      HIP_CHECK(hipMemcpyAsync(d_ssm_conv_buffers_[live_recurrent_ ^ 1U],
                               d_ssm_conv_buffers_[live_recurrent_],
                               total_conv * sizeof(float),
                               hipMemcpyDeviceToDevice, stream));
    }
  }

  // KV entries are append-only and every attention launch is bounded by its
  // explicit position. Draft entries beyond valid_context can remain in place:
  // accepted positions reuse them and rejected positions are overwritten.
  // The recurrent state is pinned where it is; BeginRecurrentWrite diverts the
  // next pass into the other buffer.
  if (RecurrentStateLags() && recurrent_log_.position != valid_context)
    throw std::logic_error("the recurrent log ends at another position");
  recurrent_log_.begin = recurrent_log_.end = valid_context;
  saved_recurrent_ = live_recurrent_;
  saved_context_ = valid_context;
  replay_last_position_ = valid_context;
  replay_captured_positions_ = 0;
  has_saved_state_ = true;
}

void QwenGpuArena::RestoreState() {
  if (!has_saved_state_) {
    throw std::logic_error("GPU state has not been saved");
  }

  live_recurrent_ = saved_recurrent_;
  recurrent_log_.position = saved_context_;
  // Verification rewinds to the saved position: the fp16 KV mirror may hold
  // rows of the rejected draft above it, so only the saved prefix stays
  // valid and the next cast must re-convert the rewritten rows.
  glimmer_kv_f16_valid_rows_ = glimmer_kv_f16_valid_rows_ < saved_context_
                                   ? glimmer_kv_f16_valid_rows_
                                   : saved_context_;
  // A rejected speculation rewinds to saved_context_; rows above it
  // may have been rewritten (or were draft-only) since the int8 shadow was
  // filled, so the next V6 launch re-quantizes from the saved prefix. No-op
  // when the switch is off (all counters 0).
  for (std::uint32_t& rows : inkling_kv8_rows) {
    rows = rows < saved_context_ ? rows : saved_context_;
  }
  // LFM2: the next ForwardToken diverts into the other buffer
  // (BeginRecurrentWrite), whose in-place short-conv state is the
  // rejected tentative state. Re-seed it from the saved buffer so the
  // committed rows re-run from the saved columns, exactly as the Qwen
  // conv_in source pointer achieves for DeltaNet layers.
  if (config_.lfm2 && d_ssm_conv_buffers_[0] != nullptr &&
      d_ssm_conv_buffers_[1] != nullptr) {
    const std::size_t total_conv =
        static_cast<std::size_t>(config_.SsmLayerCount()) *
        config_.SsmQkvSize() * config_.ssm_conv_kernel;
    if (total_conv != 0) {
      HIP_CHECK(hipMemcpyAsync(d_ssm_conv_buffers_[live_recurrent_ ^ 1U],
                               d_ssm_conv_buffers_[live_recurrent_],
                               total_conv * sizeof(float),
                               hipMemcpyDeviceToDevice, stream));
    }
  }
  SyncLivePointers();
}

bool QwenGpuArena::PrepareRecurrentLog() {
  if (recurrent_log_.learned != nullptr || !RecurrentRowsEnabled() ||
      config_.lfm2 || config_.ssm_conv_kernel != 4 ||
      config_.ssm_state_size != 128 || config_.SsmValueSize() != 128 ||
      config_.SsmLayerCount() == 0 ||
      policy_.recurrent_state_storage != QwenRecurrentStateStorage::kFp32) {
    return false;
  }
  const std::size_t values =
      config_.SsmLayerCount() * kRecurrentLogRows *
      RecurrentLogStride(config_.ssm_group_count, config_.ssm_time_step_rank);
  RecurrentPlace* place = nullptr;
  if (hipMalloc(&place, sizeof(*place)) != hipSuccess)
    return false;
  recurrent_log_.on_gpu.reset(place);
  float* learned = nullptr;
  if (hipMalloc(&learned, values * sizeof(float)) != hipSuccess)
    return false;
  recurrent_log_.learned.reset(learned);
  if (!AllocateSsmReplayLog())
    return false;
  DisableSsmReplayCapture();
  return true;
}

RecurrentRows QwenGpuArena::LoggedLayer(std::size_t index) const noexcept {
  const std::size_t heads = config_.ssm_time_step_rank;
  const std::size_t qkv_size = config_.SsmQkvSize();
  return {
      .key_heads = config_.ssm_group_count,
      .heads = config_.ssm_time_step_rank,
      .qkv_size = qkv_size,
      .log_qkv = d_ssm_replay_qkv_ + index * kSsmReplayCapacity * qkv_size,
      .log_learned = recurrent_log_.learned.get() +
                     index * kRecurrentLogRows *
                         RecurrentLogStride(config_.ssm_group_count, heads),
  };
}

bool QwenGpuArena::RecurrentStateLags() const noexcept {
  const auto& at = recurrent_log_.at[live_recurrent_];
  return at && (at->state_at != recurrent_log_.position ||
                at->conv_at != recurrent_log_.position);
}

void QwenGpuArena::SettleRecurrentBuffers(std::uint8_t buffers,
                                          std::uint32_t position,
                                          hipStream_t stream) {
  auto& at = recurrent_log_.at[buffers];
  if (!at)
    return;
  at->position = position;
  if (at->state_at != position || at->conv_at != position) {
    const std::size_t conv = config_.SsmQkvSize() * config_.ssm_conv_kernel;
    const std::size_t state =
        static_cast<std::size_t>(config_.ssm_time_step_rank) *
        config_.ssm_state_size * config_.SsmValueSize();
    for (std::size_t i = 0; i < config_.SsmLayerCount(); ++i) {
      auto layer = LoggedLayer(i);
      layer.conv_state = d_ssm_conv_buffers_[buffers] + i * conv;
      layer.state =
          static_cast<float*>(d_ssm_deltanet_buffers_[buffers]) + i * state;
      layer.place = *at;
      LaunchRecurrentSettle(layer, stream);
    }
  }
  at.reset();
}

// Goes on in the other buffers, and writes the pinned ones back while the logs
// still have the rows they lack.
void QwenGpuArena::MoveOffPinnedState(hipStream_t stream) {
  const std::uint8_t other = live_recurrent_ ^ 1U;
  const std::size_t layers = config_.SsmLayerCount();
  HIP_CHECK(hipMemcpyAsync(
      d_ssm_conv_buffers_[other], d_ssm_conv_buffers_[live_recurrent_],
      layers * config_.SsmQkvSize() * config_.ssm_conv_kernel * sizeof(float),
      hipMemcpyDeviceToDevice, stream));
  HIP_CHECK(hipMemcpyAsync(
      d_ssm_deltanet_buffers_[other], d_ssm_deltanet_buffers_[live_recurrent_],
      layers * config_.ssm_time_step_rank * config_.ssm_state_size *
          config_.SsmValueSize() * sizeof(float),
      hipMemcpyDeviceToDevice, stream));
  recurrent_log_.at[other] = recurrent_log_.at[live_recurrent_];
  SettleRecurrentBuffers(live_recurrent_, saved_context_, stream);
  live_recurrent_ = other;
  SyncLivePointers();
}

void QwenGpuArena::SettleRecurrentState(hipStream_t stream) {
  if (!RecurrentStateLags())
    return;
  const bool pinned = has_saved_state_ && live_recurrent_ == saved_recurrent_;
  if (pinned && recurrent_log_.position != saved_context_)
    MoveOffPinnedState(stream);
  SettleRecurrentBuffers(live_recurrent_, recurrent_log_.position, stream);
}

RecurrentLogPass QwenGpuArena::BeginRecurrentLogPass(std::uint32_t position,
                                                     std::uint32_t rows,
                                                     hipStream_t stream) {
  RecurrentLog& log = recurrent_log_;
  if (!RecurrentStateLags())
    log.at[live_recurrent_] = RecurrentPlace{position, position, position};
  else if (log.position != position)
    throw std::logic_error("the recurrent log ends at another position");
  // The state moves on where it is, and new rows take the slots of old ones:
  // for a pinned state only as long as it can still be brought to its position.
  if (has_saved_state_ && live_recurrent_ == saved_recurrent_ &&
      (RecurrentStateAt(log.at[live_recurrent_]->state_at, position) >
           saved_context_ ||
       position + rows > saved_context_ + kSsmReplayCapacity - 4)) {
    MoveOffPinnedState(stream);
  }
  auto& at = *log.at[live_recurrent_];
  at.position = position;
  const RecurrentLogPass pass{
      .conv = d_ssm_conv_state,
      .state = static_cast<float*>(d_ssm_deltanet_state),
      .place = at};
  at.state_at = RecurrentStateAt(at.state_at, position);
  if (position < log.begin || position > log.end)
    log.begin = position;
  log.end = position + rows;
  log.position = position + rows;
  log.last = true;
  return pass;
}

bool QwenGpuArena::KeepLoggedRows(std::uint32_t position, std::uint32_t rows) {
  RecurrentLog& log = recurrent_log_;
  if (log.begin == log.end || position != log.position ||
      !CanReplaySsmPosition(position) || position + rows > log.end) {
    return false;
  }
  log.position += rows;
  return true;
}

QwenRecurrentStateIo QwenGpuArena::BeginRecurrentWrite() {
  if (RecurrentStateLags())
    throw std::logic_error("the recurrent state is behind its log");
  recurrent_log_.last = false;
  recurrent_log_.begin = recurrent_log_.end = 0;
  assert(d_ssm_conv_state == d_ssm_conv_buffers_[live_recurrent_] &&
         d_ssm_deltanet_state == d_ssm_deltanet_buffers_[live_recurrent_]);
  source_recurrent_ = live_recurrent_;
  // Writing into the pinned buffer would destroy the rollback point, so the
  // first pass after SaveState or RestoreState writes the other one. Buffer 1
  // exists whenever a state has been saved.
  if (has_saved_state_ && live_recurrent_ == saved_recurrent_) {
    live_recurrent_ ^= 1U;
    SyncLivePointers();
  }
  recurrent_log_.at[live_recurrent_].reset();
  return {
      .conv_in = d_ssm_conv_buffers_[source_recurrent_],
      .conv_out = d_ssm_conv_buffers_[live_recurrent_],
      .recurrent_in = d_ssm_deltanet_buffers_[source_recurrent_],
      .recurrent_out = d_ssm_deltanet_buffers_[live_recurrent_],
  };
}

std::uint64_t QwenGpuArena::RecurrentIoIdentity() const noexcept {
  if (recurrent_log_.last)
    return 4U | live_recurrent_;
  return (static_cast<std::uint64_t>(source_recurrent_) << 1U) |
         live_recurrent_;
}

bool QwenGpuArena::AllocateSsmReplayLog() {
  // key the already-allocated check on the enabled flag, which is
  // allocated on every path below; a zero-layer (llama) log's qkv malloc of
  // 0 bytes may return nullptr and would otherwise re-allocate (leaking the
  // enabled buffer) on every SaveState.
  if (d_ssm_replay_enabled_ != nullptr) {
    return false;
  }

  const std::size_t layer_slots =
      static_cast<std::size_t>(config_.SsmLayerCount()) * kSsmReplayCapacity;
  // The ones that an attempt without enough memory left behind are used.
  if (d_ssm_replay_qkv_ == nullptr)
    HIP_CHECK(hipMalloc(&d_ssm_replay_qkv_,
                        layer_slots * config_.SsmQkvSize() * sizeof(float)));
  if (d_ssm_replay_alpha_ == nullptr)
    HIP_CHECK(
        hipMalloc(&d_ssm_replay_alpha_,
                  layer_slots * config_.ssm_time_step_rank * sizeof(float)));
  if (d_ssm_replay_beta_ == nullptr)
    HIP_CHECK(
        hipMalloc(&d_ssm_replay_beta_,
                  layer_slots * config_.ssm_time_step_rank * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_ssm_replay_enabled_, sizeof(std::uint32_t)));
  return true;
}

void QwenGpuArena::ReserveSsmReplayLog() {
  if (AllocateSsmReplayLog())
    DisableSsmReplayCapture();
}

bool QwenGpuArena::BeginSsmReplayCapture() {
  const bool allocated = AllocateSsmReplayLog();
  HIP_CHECK(
      hipMemsetAsync(d_ssm_replay_enabled_, 1, sizeof(std::uint32_t), stream));
  replay_capture_active_ = true;
  replay_last_position_ = saved_context_;
  replay_captured_positions_ = 0;
  return allocated;
}

void QwenGpuArena::DisableSsmReplayCapture() {
  if (d_ssm_replay_enabled_ != nullptr) {
    HIP_CHECK(hipMemsetAsync(d_ssm_replay_enabled_, 0, sizeof(std::uint32_t),
                             stream));
  }
  replay_capture_active_ = false;
}

void QwenGpuArena::MarkSsmReplayPosition(std::uint32_t position) noexcept {
  if (replay_capture_active_ && position >= saved_context_) {
    replay_last_position_ = std::max(replay_last_position_, position);
    replay_captured_positions_ =
        std::max(replay_captured_positions_,
                 static_cast<std::size_t>(position - saved_context_) + 1);
  }
}

bool QwenGpuArena::CanReplaySsmPosition(std::uint32_t position) const noexcept {
  if (const RecurrentLog& log = recurrent_log_; log.begin != log.end) {
    return has_saved_state_ && log.begin <= saved_context_ &&
           position >= saved_context_ && position < log.end &&
           log.end <= saved_context_ + kSsmReplayCapacity - 4;
  }
  if (!has_saved_state_ || d_ssm_replay_qkv_ == nullptr ||
      replay_captured_positions_ == 0) {
    return false;
  }
  return replay_captured_positions_ <= kSsmReplayCapacity &&
         position >= saved_context_ && position <= replay_last_position_;
}

SsmReplayCapture QwenGpuArena::GetSsmReplayCapture() const noexcept {
  return {
      .qkv = d_ssm_replay_qkv_,
      .alpha = d_ssm_replay_alpha_,
      .beta = d_ssm_replay_beta_,
      .position = d_prompt_tokens + 1,
      .enabled = d_ssm_replay_enabled_,
  };
}

const float* QwenGpuArena::GetReplayQkv(std::uint32_t layer,
                                        std::uint32_t position) const {
  if (!CanReplaySsmPosition(position)) {
    throw std::out_of_range("SSM replay position is outside the capture");
  }
  const std::size_t slot =
      static_cast<std::size_t>(position) % kSsmReplayCapacity;
  const std::size_t offset =
      (static_cast<std::size_t>(config_.SsmLayerIndex(layer)) *
           kSsmReplayCapacity +
       slot) *
      config_.SsmQkvSize();
  return d_ssm_replay_qkv_ + offset;
}

const float* QwenGpuArena::GetReplayAlpha(std::uint32_t layer,
                                          std::uint32_t position) const {
  if (!CanReplaySsmPosition(position)) {
    throw std::out_of_range("SSM replay position is outside the capture");
  }
  const std::size_t slot =
      static_cast<std::size_t>(position) % kSsmReplayCapacity;
  const std::size_t offset =
      (static_cast<std::size_t>(config_.SsmLayerIndex(layer)) *
           kSsmReplayCapacity +
       slot) *
      config_.ssm_time_step_rank;
  return d_ssm_replay_alpha_ + offset;
}

const float* QwenGpuArena::GetReplayBeta(std::uint32_t layer,
                                         std::uint32_t position) const {
  if (!CanReplaySsmPosition(position)) {
    throw std::out_of_range("SSM replay position is outside the capture");
  }
  const std::size_t slot =
      static_cast<std::size_t>(position) % kSsmReplayCapacity;
  const std::size_t offset =
      (static_cast<std::size_t>(config_.SsmLayerIndex(layer)) *
           kSsmReplayCapacity +
       slot) *
      config_.ssm_time_step_rank;
  return d_ssm_replay_beta_ + offset;
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
