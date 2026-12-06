#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/snapshot_transfer.hpp"
#include "src/models/flint/hip/flint_attention.hpp"  // K2 int8 switch
#include "src/models/glimmer/hip/glimmer_attention.hpp"
#include "src/models/inkling2/hip/inkling2_kernels.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/detail/kv_q8_store.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"

namespace superroc::hip {
namespace {

constexpr std::uint32_t kMaxPromptBatch = 4096;
constexpr std::size_t kMaxTargetLayerTaps = 5;
constexpr std::array<std::uint8_t, 8> kCompactSnapshotMagic = {
    'G', 'Q', 'K', 'V', 'S', 'N', 'P', '1'};
constexpr std::uint32_t kCompactSnapshotVersion = 1;
constexpr std::size_t kCompactSnapshotHeaderBytes = 80;

std::size_t CheckedMultiply(std::size_t left, std::size_t right) {
  if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
    throw std::overflow_error("Qwen GPU allocation size overflows");
  }
  return left * right;
}

// Off-by-default per-buffer accounting for the inkling snapshot
// writer. SUPERROC_INK_SNAP_DEBUG=1 prints every device buffer the inkling
// branch of SaveSnapshot copies, with its bytes and the capture position.
bool InklingSnapDebugEnabled() {
  static const bool enabled = std::getenv("SUPERROC_INK_SNAP_DEBUG") != nullptr;
  return enabled;
}

void InklingSnapCopy(const char* buffer, std::size_t bytes,
                     std::uint32_t valid_context) {
  if (!InklingSnapDebugEnabled()) {
    return;
  }
  std::fprintf(stderr, "inkling-snapshot valid=%u buffer=%s bytes=%zu\n",
               valid_context, buffer, bytes);
}

std::size_t CheckedSum(std::size_t left, std::size_t right) {
  if (right > std::numeric_limits<std::size_t>::max() - left) {
    throw std::overflow_error("Qwen GPU allocation total overflows");
  }
  return left + right;
}

void CheckedAdd(std::size_t value, std::size_t* total) {
  *total = CheckedSum(*total, value);
}

/// INKLING2 device-snapshot bytes at `valid_context`: the full slots' rows
/// [0, valid) as K then V blocks (F16 halves, matching the loop's planes),
/// the local slots' last min(valid, window) ring rows per slot in position
/// order as K then V blocks (F16), and the per-slot conv state (F32).
/// A local slot's ring holds position p
/// at row p % window and attention never reads older than `window` rows, so
/// rows before valid - saved are dead. Must stay identical to what the
/// inkling branch of SaveSnapshot stores (the cache path refuses a snapshot
/// whose PayloadBytes differs from its reservation).
std::size_t InklingSnapshotBytes(const core::ModelConfig& config,
                                 const models::inkling2::KvGeometry& geometry,
                                 std::uint32_t valid_context,
                                 std::uint32_t window) {
  const std::size_t row_halves =
      CheckedMultiply(config.num_key_value_heads, config.head_dim);
  const std::uint32_t saved_rows =
      std::min(valid_context, std::max(window, 1U));
  std::size_t total = 0;
  const std::size_t full_halves = CheckedMultiply(
      CheckedMultiply(static_cast<std::size_t>(geometry.full_slots),
                      row_halves),
      valid_context);
  CheckedAdd(CheckedMultiply(full_halves, 2 * sizeof(std::uint16_t)), &total);
  CheckedAdd(
      CheckedMultiply(CheckedMultiply(CheckedMultiply(static_cast<std::size_t>(
                                                          geometry.local_slots),
                                                      row_halves),
                                      saved_rows),
                      2 * sizeof(std::uint16_t)),
      &total);
  CheckedAdd(
      CheckedMultiply(
          CheckedMultiply(static_cast<std::size_t>(config.LoopSlotCount()),
                          models::inkling2::ConvStateFloats(config)),
          sizeof(float)),
      &total);
  return total;
}

void AddAllocation(std::size_t elements, std::size_t element_bytes,
                   std::size_t* total) {
  CheckedAdd(CheckedMultiply(elements, element_bytes), total);
}

void ThrowOnHipError(hipError_t error, std::string_view operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

// Opt-in window-compact device snapshots (read once; "1" enables,
// anything else keeps today's full copy).
bool SnapshotSwaCompactEnabled() {
  static const bool enabled = [] {
    const char* flag = std::getenv("SUPERROC_SNAPSHOT_SWA_COMPACT");
    return flag != nullptr && std::strcmp(flag, "1") == 0;
  }();
  return enabled;
}

// Positions of attention row block `layer` kept in a compact snapshot:
// the trailing window for SWA layers, everything for full layers.
std::uint32_t SwaCompactKept(const core::ModelConfig& config,
                             std::uint32_t layer, std::uint32_t valid) {
  const std::uint32_t window = config.LayerSwaWindow(layer);
  if (window == 0 || valid <= window) {
    return valid;
  }
  return window;
}

template<typename T>
  requires(std::is_unsigned_v<T>)
void PutLittleEndian(std::span<std::uint8_t> destination, std::size_t offset,
                     T value) {
  if (offset > destination.size() || sizeof(T) > destination.size() - offset) {
    throw std::length_error("Qwen compact snapshot header is truncated");
  }
  for (std::size_t byte = 0; byte < sizeof(T); ++byte) {
    destination[offset + byte] =
        static_cast<std::uint8_t>(value >> (byte * 8U));
  }
}

template<typename T>
  requires(std::is_unsigned_v<T>)
T GetLittleEndian(std::span<const std::uint8_t> source, std::size_t offset) {
  if (offset > source.size() || sizeof(T) > source.size() - offset) {
    throw std::invalid_argument("Qwen compact snapshot header is truncated");
  }
  T value = 0;
  for (std::size_t byte = 0; byte < sizeof(T); ++byte) {
    value |= static_cast<T>(source[offset + byte]) << (byte * 8U);
  }
  return value;
}

std::size_t SizeFromU64(std::uint64_t value) {
  if (value > std::numeric_limits<std::size_t>::max()) {
    throw std::overflow_error("Qwen compact snapshot size overflows");
  }
  return static_cast<std::size_t>(value);
}

struct CompactSnapshotLayout {
  std::uint32_t attention_layers{0};
  std::uint32_t kv_width{0};
  std::uint32_t max_context{0};
  std::uint32_t valid_context{0};
  QwenKvCacheStorage kv_storage{QwenKvCacheStorage::kFp32};
  QwenRecurrentStateStorage recurrent_state_storage{
      QwenRecurrentStateStorage::kFp32};
  std::size_t live_kv_elements_per_plane{0};
  std::size_t live_kv_bytes_per_plane{0};
  std::size_t conv_elements{0};
  std::size_t conv_bytes{0};
  std::size_t deltanet_elements{0};
  std::size_t deltanet_bytes{0};
  std::size_t k_offset{kCompactSnapshotHeaderBytes};
  std::size_t v_offset{0};
  std::size_t live_kv_scale_bytes_per_plane{0};
  std::size_t k_scale_offset{0};
  std::size_t v_scale_offset{0};
  std::size_t conv_offset{0};
  std::size_t deltanet_offset{0};
  std::size_t total_bytes{0};
  std::size_t rope_offset{0};
  models::qwen::vision::RopeLayout rope;
};

CompactSnapshotLayout MakeCompactSnapshotLayout(
    std::uint32_t attention_layers, std::uint32_t kv_width,
    std::uint32_t max_context, std::uint32_t valid_context,
    QwenKvCacheStorage kv_storage,
    QwenRecurrentStateStorage recurrent_state_storage,
    std::size_t conv_elements, std::size_t deltanet_elements,
    std::size_t image_count = 0) {
  CompactSnapshotLayout layout{
      .attention_layers = attention_layers,
      .kv_width = kv_width,
      .max_context = max_context,
      .valid_context = valid_context,
      .kv_storage = kv_storage,
      .recurrent_state_storage = recurrent_state_storage,
      .conv_elements = conv_elements,
      .deltanet_elements = deltanet_elements,
  };
  const std::size_t kv_element_bytes =
      kv_storage == QwenKvCacheStorage::kFp16   ? sizeof(std::uint16_t)
      : kv_storage == QwenKvCacheStorage::kInt8 ? sizeof(std::int8_t)
                                                : sizeof(float);
  layout.live_kv_elements_per_plane = CheckedMultiply(
      CheckedMultiply(attention_layers, valid_context), kv_width);
  layout.live_kv_bytes_per_plane =
      CheckedMultiply(layout.live_kv_elements_per_plane, kv_element_bytes);
  layout.conv_bytes = CheckedMultiply(conv_elements, sizeof(float));
  layout.deltanet_bytes =
      CheckedMultiply(deltanet_elements,
                      QwenRecurrentStateElementBytes(recurrent_state_storage));
  layout.v_offset = CheckedSum(layout.k_offset, layout.live_kv_bytes_per_plane);
  if (kv_storage == QwenKvCacheStorage::kInt8) {
    // One fp16 scale per 32 int8 elements; the width stays a multiple of 32
    // (the allocator and the continuation layout enforce it), so every scale
    // block is whole.
    if (kv_width % kQwenQ8BlockSize != 0) {
      throw std::length_error("Q8 compact snapshot width is not a block row");
    }
    layout.live_kv_scale_bytes_per_plane =
        CheckedMultiply(layout.live_kv_elements_per_plane / kQwenQ8BlockSize,
                        sizeof(std::uint16_t));
    layout.k_scale_offset =
        CheckedSum(layout.v_offset, layout.live_kv_bytes_per_plane);
    layout.v_scale_offset =
        CheckedSum(layout.k_scale_offset, layout.live_kv_scale_bytes_per_plane);
    layout.conv_offset =
        CheckedSum(layout.v_scale_offset, layout.live_kv_scale_bytes_per_plane);
  } else {
    layout.conv_offset =
        CheckedSum(layout.v_offset, layout.live_kv_bytes_per_plane);
  }
  layout.deltanet_offset = CheckedSum(layout.conv_offset, layout.conv_bytes);
  layout.total_bytes =
      CheckedSum(layout.deltanet_offset, layout.deltanet_bytes);
  layout.rope_offset = layout.total_bytes;
  layout.total_bytes =
      CheckedSum(layout.total_bytes, CheckedMultiply(image_count, 12));
  return layout;
}

CompactSnapshotLayout ParseCompactSnapshotLayout(
    std::span<const std::uint8_t> payload) {
  if (payload.size() < kCompactSnapshotHeaderBytes ||
      !std::equal(kCompactSnapshotMagic.begin(), kCompactSnapshotMagic.end(),
                  payload.begin())) {
    throw std::invalid_argument("Qwen compact snapshot header is invalid");
  }
  const auto version = GetLittleEndian<std::uint32_t>(payload, 8);
  const auto image_count = GetLittleEndian<std::uint32_t>(payload, 72);
  if ((version != kCompactSnapshotVersion && version != 2) ||
      image_count > GetLittleEndian<std::uint32_t>(payload, 28) ||
      (version == 1 && image_count != 0) ||
      GetLittleEndian<std::uint32_t>(payload, 12) !=
          kCompactSnapshotHeaderBytes ||
      GetLittleEndian<std::uint32_t>(payload, 76) != 0) {
    throw std::invalid_argument("Qwen compact snapshot version is invalid");
  }

  const std::uint32_t kv_storage_value =
      GetLittleEndian<std::uint32_t>(payload, 32);
  const std::uint32_t recurrent_storage_value =
      GetLittleEndian<std::uint32_t>(payload, 36);
  if (kv_storage_value >
          static_cast<std::uint32_t>(QwenKvCacheStorage::kInt8) ||
      recurrent_storage_value >
          static_cast<std::uint32_t>(QwenRecurrentStateStorage::kBf16)) {
    throw std::invalid_argument("Qwen compact snapshot precision is invalid");
  }

  auto layout = MakeCompactSnapshotLayout(
      GetLittleEndian<std::uint32_t>(payload, 16),
      GetLittleEndian<std::uint32_t>(payload, 20),
      GetLittleEndian<std::uint32_t>(payload, 24),
      GetLittleEndian<std::uint32_t>(payload, 28),
      static_cast<QwenKvCacheStorage>(kv_storage_value),
      static_cast<QwenRecurrentStateStorage>(recurrent_storage_value),
      SizeFromU64(GetLittleEndian<std::uint64_t>(payload, 48)),
      SizeFromU64(GetLittleEndian<std::uint64_t>(payload, 56)), image_count);
  if (layout.live_kv_elements_per_plane !=
          SizeFromU64(GetLittleEndian<std::uint64_t>(payload, 40)) ||
      layout.total_bytes !=
          SizeFromU64(GetLittleEndian<std::uint64_t>(payload, 64)) ||
      layout.total_bytes != payload.size()) {
    throw std::invalid_argument("Qwen compact snapshot size is invalid");
  }
  for (std::size_t i = 0; i < image_count; ++i) {
    const auto offset = layout.rope_offset + i * 12;
    layout.rope.images.push_back(
        {GetLittleEndian<std::uint32_t>(payload, offset),
         GetLittleEndian<std::uint32_t>(payload, offset + 4),
         GetLittleEndian<std::uint32_t>(payload, offset + 8)});
  }
  layout.rope.Validate(layout.max_context);
  return layout;
}

}  // namespace

models::qwen::vision::RopeLayout QwenGpuSnapshot::ReadRopeLayout(
    std::span<const std::uint8_t> payload) {
  return ParseCompactSnapshotLayout(payload).rope;
}

QwenGpuSnapshot::~QwenGpuSnapshot() {
  if (d_inkling_full_ != nullptr) {
    (void)hipFree(d_inkling_full_);
  }
  if (d_inkling_ring_ != nullptr) {
    (void)hipFree(d_inkling_ring_);
  }
  if (d_inkling_conv_ != nullptr) {
    (void)hipFree(d_inkling_conv_);
  }
  if (d_kv_f32_ != nullptr) {
    (void)hipFree(d_kv_f32_);
  }
  if (d_kv_f16_ != nullptr) {
    (void)hipFree(d_kv_f16_);
  }
  if (d_kv_i8_ != nullptr) {
    (void)hipFree(d_kv_i8_);
  }
  if (d_kv_scale_ != nullptr) {
    (void)hipFree(d_kv_scale_);
  }
  if (d_ssm_conv_ != nullptr) {
    (void)hipFree(d_ssm_conv_);
  }
  if (d_ssm_deltanet_ != nullptr) {
    (void)hipFree(d_ssm_deltanet_);
  }
}

std::size_t QwenGpuSnapshot::CompactPayloadBytes() const {
  if (is_inkling_) {
    throw std::logic_error("inkling2 compact snapshots are not supported");
  }
  // When the device snapshot is window-compacted, the host compact
  // layout still describes the FULL layout, so report that full size: the
  // disk store prices (and capacity-skips) the snapshot instead of trusting a
  // compact size SerializeCompact cannot produce (it throws below).
  // compact_swa_ intentionally changes nothing here; the guard documents it.
  if (compact_swa_) {
    const std::size_t recurrent_layers = num_layers_ - attention_layers_;
    return MakeCompactSnapshotLayout(
               attention_layers_, kv_width_, max_context_, valid_context_,
               kv_storage_, recurrent_state_storage_,
               CheckedMultiply(recurrent_layers, conv_elements_per_layer_),
               CheckedMultiply(recurrent_layers, deltanet_elements_per_layer_),
               vision_layout_.images.size())
        .total_bytes;
  }
  const std::size_t recurrent_layers = num_layers_ - attention_layers_;
  return MakeCompactSnapshotLayout(
             attention_layers_, kv_width_, max_context_, valid_context_,
             kv_storage_, recurrent_state_storage_,
             CheckedMultiply(recurrent_layers, conv_elements_per_layer_),
             CheckedMultiply(recurrent_layers, deltanet_elements_per_layer_),
             vision_layout_.images.size())
      .total_bytes;
}

std::size_t QwenGpuSnapshot::SerializeCompact(
    std::span<std::uint8_t> destination) const {
  if (is_inkling_) {
    throw std::logic_error("inkling2 compact snapshots are not supported");
  }
  // The persistent path was never taught the window-compacted
  // device layout; copying full-layout rows out of compact buffers reads past
  // the end. Refuse loudly: every disk-write caller catches this and skips
  // the write (continuation_disk_store.cpp PublishImage / Impl::Save,
  // text_model_runner.cpp request-commit), so the request never fails.
  if (compact_swa_) {
    throw std::runtime_error("window-compacted snapshot cannot be serialized");
  }
  if (full_attention_interval_ == 0 || attention_layers_ > num_layers_ ||
      conv_elements_ != CheckedMultiply(num_layers_ - attention_layers_,
                                        conv_elements_per_layer_) ||
      deltanet_elements_ != CheckedMultiply(num_layers_ - attention_layers_,
                                            deltanet_elements_per_layer_)) {
    throw std::logic_error("Qwen compact snapshot metadata is invalid");
  }
  const std::size_t recurrent_layers = num_layers_ - attention_layers_;
  const auto layout = MakeCompactSnapshotLayout(
      attention_layers_, kv_width_, max_context_, valid_context_, kv_storage_,
      recurrent_state_storage_,
      CheckedMultiply(recurrent_layers, conv_elements_per_layer_),
      CheckedMultiply(recurrent_layers, deltanet_elements_per_layer_),
      vision_layout_.images.size());
  if (destination.size() != layout.total_bytes) {
    throw std::invalid_argument(
        "Qwen compact snapshot destination size is invalid");
  }
  // Only the header has reserved bytes. Every payload byte is overwritten
  // below; clearing it first needlessly competes with inference for bandwidth.
  std::fill_n(destination.begin(), kCompactSnapshotHeaderBytes,
              std::uint8_t{0});
  std::copy(kCompactSnapshotMagic.begin(), kCompactSnapshotMagic.end(),
            destination.begin());
  PutLittleEndian<std::uint32_t>(destination, 8,
                                 vision_layout_.images.empty() ? 1U : 2U);
  PutLittleEndian<std::uint32_t>(destination, 72, vision_layout_.images.size());
  PutLittleEndian<std::uint32_t>(
      destination, 12, static_cast<std::uint32_t>(kCompactSnapshotHeaderBytes));
  PutLittleEndian<std::uint32_t>(destination, 16, attention_layers_);
  PutLittleEndian<std::uint32_t>(destination, 20, kv_width_);
  PutLittleEndian<std::uint32_t>(destination, 24, max_context_);
  PutLittleEndian<std::uint32_t>(destination, 28, valid_context_);
  PutLittleEndian<std::uint32_t>(destination, 32,
                                 static_cast<std::uint32_t>(kv_storage_));
  PutLittleEndian<std::uint32_t>(
      destination, 36, static_cast<std::uint32_t>(recurrent_state_storage_));
  PutLittleEndian<std::uint64_t>(
      destination, 40,
      static_cast<std::uint64_t>(layout.live_kv_elements_per_plane));
  PutLittleEndian<std::uint64_t>(
      destination, 48, static_cast<std::uint64_t>(layout.conv_elements));
  PutLittleEndian<std::uint64_t>(
      destination, 56, static_cast<std::uint64_t>(layout.deltanet_elements));
  PutLittleEndian<std::uint64_t>(
      destination, 64, static_cast<std::uint64_t>(layout.total_bytes));

  SnapshotTransfer transfer;
  if (layout.live_kv_bytes_per_plane != 0) {
    const std::size_t kv_element_bytes =
        kv_storage_ == QwenKvCacheStorage::kFp16   ? sizeof(std::uint16_t)
        : kv_storage_ == QwenKvCacheStorage::kInt8 ? sizeof(std::int8_t)
                                                   : sizeof(float);
    const std::size_t source_pitch = CheckedMultiply(
        CheckedMultiply(valid_context_, kv_width_), kv_element_bytes);
    const void* source = kv_storage_ == QwenKvCacheStorage::kFp16   ? d_kv_f16_
                         : kv_storage_ == QwenKvCacheStorage::kInt8 ? d_kv_i8_
                                                                    : d_kv_f32_;
    if (source == nullptr) {
      throw std::logic_error("Qwen compact snapshot has no KV storage");
    }
    transfer.Copy2D(destination.data() + layout.k_offset,
                    layout.live_kv_bytes_per_plane / attention_layers_, source,
                    source_pitch,
                    layout.live_kv_bytes_per_plane / attention_layers_,
                    attention_layers_);
    const auto* source_bytes = static_cast<const std::uint8_t*>(source);
    const std::size_t full_plane_bytes =
        CheckedMultiply(kv_elements_per_plane_, kv_element_bytes);
    transfer.Copy2D(destination.data() + layout.v_offset,
                    layout.live_kv_bytes_per_plane / attention_layers_,
                    source_bytes + full_plane_bytes, source_pitch,
                    layout.live_kv_bytes_per_plane / attention_layers_,
                    attention_layers_);
    if (kv_storage_ == QwenKvCacheStorage::kInt8) {
      // Scale planes follow the same token-major K-then-V split at one fp16
      // per 32 elements.
      if (d_kv_scale_ == nullptr) {
        throw std::logic_error("Qwen compact snapshot has no KV scale plane");
      }
      const std::size_t scale_width = kv_width_ / kQwenQ8BlockSize;
      const std::size_t scale_pitch =
          CheckedMultiply(valid_context_, scale_width * sizeof(std::uint16_t));
      const std::size_t full_scale_plane_bytes = CheckedMultiply(
          kv_elements_per_plane_ / kQwenQ8BlockSize, sizeof(std::uint16_t));
      transfer.Copy2D(destination.data() + layout.k_scale_offset,
                      layout.live_kv_scale_bytes_per_plane / attention_layers_,
                      d_kv_scale_, scale_pitch,
                      layout.live_kv_scale_bytes_per_plane / attention_layers_,
                      attention_layers_);
      transfer.Copy2D(destination.data() + layout.v_scale_offset,
                      layout.live_kv_scale_bytes_per_plane / attention_layers_,
                      static_cast<const std::uint8_t*>(d_kv_scale_) +
                          full_scale_plane_bytes,
                      scale_pitch,
                      layout.live_kv_scale_bytes_per_plane / attention_layers_,
                      attention_layers_);
    }
  }
  if (layout.conv_bytes != 0) {
    transfer.Copy(destination.data() + layout.conv_offset, d_ssm_conv_,
                  layout.conv_bytes);
  }
  if (layout.deltanet_bytes != 0) {
    transfer.Copy(destination.data() + layout.deltanet_offset, d_ssm_deltanet_,
                  layout.deltanet_bytes);
  }
  vision_layout_.Validate(max_context_);
  for (std::size_t i = 0; i < vision_layout_.images.size(); ++i) {
    const auto& grid = vision_layout_.images[i];
    const auto offset = layout.rope_offset + i * 12;
    PutLittleEndian<std::uint32_t>(destination, offset, grid.offset);
    PutLittleEndian<std::uint32_t>(destination, offset + 4, grid.height);
    PutLittleEndian<std::uint32_t>(destination, offset + 8, grid.width);
  }
  return destination.size();
}

QwenGpuMemoryUsage QwenGpuArena::EstimateMemoryUsage(
    const core::ModelConfig& config, std::uint32_t max_context,
    QwenExecutionPolicy policy) {
  const std::size_t context = std::max(max_context, 1U);
  const std::size_t batch = std::min<std::size_t>(context, kMaxPromptBatch);
  const std::size_t hidden = config.hidden_size;
  const std::size_t intermediate = config.intermediate_size;
  const std::size_t attention = config.AttentionSize();
  const std::size_t kv =
      CheckedMultiply(config.num_key_value_heads, config.head_dim);
  const std::size_t q_projection = CheckedMultiply(2, attention);
  const std::size_t ssm_qkv = config.SsmQkvSize();
  const std::size_t recurrent =
      std::max<std::size_t>(attention, config.ssm_inner_size);
  const std::size_t projection = std::max(q_projection, ssm_qkv);
  const std::size_t time_step = config.ssm_time_step_rank;

  QwenGpuMemoryUsage usage;
  auto& scratch = usage.temporary_scratch_bytes;
  AddAllocation(CheckedMultiply(batch, hidden), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, hidden), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, attention), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, kv), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, kv), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, hidden), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, intermediate), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, intermediate), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, intermediate), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, hidden), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, projection), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, ssm_qkv), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, recurrent), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, recurrent), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, time_step), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, time_step), sizeof(float), &scratch);
  AddAllocation(
      CheckedMultiply(CheckedMultiply(batch, config.ssm_group_count), 3),
      sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(CheckedMultiply(batch, time_step), 2),
                sizeof(float), &scratch);
  AddAllocation(config.vocab_size, sizeof(float), &scratch);
  AddAllocation(std::max<std::size_t>(batch, 2), sizeof(std::uint32_t),
                &scratch);
  AddAllocation(CheckedMultiply(kMaxTargetLayerTaps, hidden), sizeof(float),
                &scratch);

  const std::size_t maximum_scratch_width = std::max<std::size_t>(
      {intermediate, hidden, projection,
       CheckedSum(ssm_qkv, CheckedSum(config.ssm_inner_size,
                                      CheckedMultiply(2, time_step)))});
  const std::size_t scratch_elements =
      CheckedMultiply(batch, maximum_scratch_width);
  AddAllocation(scratch_elements, sizeof(hip_bfloat16), &scratch);

  const std::size_t q8_rows = CheckedMultiply((batch + 15) / 16, 16);
  const std::size_t q8_row_elements = scratch_elements / batch;
  const std::size_t q8_elements = CheckedMultiply(q8_rows, q8_row_elements);
  const std::size_t q8_blocks = (q8_elements + 31) / 32;
  CheckedAdd(CheckedMultiply(CheckedMultiply(q8_blocks, sizeof(float)), 10),
             &scratch);
  CheckedAdd(4096, &scratch);

  AddAllocation(detail::DecodeAttentionScratchElements(
                    config.num_attention_heads, config.head_dim),
                sizeof(float), &scratch);

  const std::size_t maximum_weight_width =
      std::max<std::size_t>({q_projection, kv, attention, intermediate, ssm_qkv,
                             config.ssm_inner_size, time_step});
  const std::size_t maximum_weight =
      CheckedMultiply(hidden, maximum_weight_width);
  AddAllocation(maximum_weight, sizeof(hip_bfloat16), &scratch);

  auto& state = usage.request_state_bytes;
  const std::size_t total_kv = CheckedMultiply(
      CheckedMultiply(CheckedMultiply(config.FullAttentionLayerCount(), kv),
                      context),
      1);
  if (policy.UsesInt8AttentionKv()) {
    // int8 plane (1 byte per element, K then V) plus the
    // fp16 scale plane (one value per 32 elements, K then V).
    if (total_kv % kQwenQ8BlockSize != 0) {
      throw std::length_error("Q8 KV plane is not a multiple of 32 elements");
    }
    AddAllocation(CheckedMultiply(total_kv, 2), sizeof(std::int8_t), &state);
    AddAllocation(CheckedMultiply(total_kv / kQwenQ8BlockSize, 2),
                  sizeof(std::uint16_t), &state);
  } else {
    AddAllocation(
        CheckedMultiply(total_kv, 2),
        policy.UsesFp16AttentionKv() ? sizeof(std::uint16_t) : sizeof(float),
        &state);
  }
  // The fp16 plane is additive. The fp32 allocation above stays.
  if (policy.glimmer_fp16_kv) {
    AddAllocation(CheckedMultiply(total_kv, 2), sizeof(std::uint16_t), &state);
  }

  const std::size_t total_conv = CheckedMultiply(
      CheckedMultiply(config.SsmLayerCount(), ssm_qkv), config.ssm_conv_kernel);
  AddAllocation(total_conv, sizeof(float), &state);
  const std::size_t total_deltanet = CheckedMultiply(
      CheckedMultiply(CheckedMultiply(config.SsmLayerCount(), time_step),
                      config.ssm_state_size),
      config.SsmValueSize());
  AddAllocation(total_deltanet,
                QwenRecurrentStateElementBytes(policy.recurrent_state_storage),
                &state);
  return usage;
}

QwenGpuMemoryUsage QwenGpuArena::GetMemoryUsage() const {
  return EstimateMemoryUsage(config_, max_context_, policy_);
}

std::size_t QwenGpuArena::SnapshotPayloadBytes(
    std::uint32_t valid_context) const {
  if (policy_.UsesInt8AttentionKv()) {
    // Direct accounting: both int8 planes at one byte per element plus both
    // scale planes at one fp16 per 32 elements, then conv + DeltaNet.
    if (valid_context > max_context_)
      throw std::length_error("Qwen snapshot exceeds the context length");
    const std::size_t kv_width = config_.num_key_value_heads * config_.head_dim;
    if (kv_width % kQwenQ8BlockSize != 0) {
      throw std::length_error("Q8 KV plane is not a multiple of 32 elements");
    }
    const std::size_t live_per_plane = CheckedMultiply(
        CheckedMultiply(config_.FullAttentionLayerCount(), valid_context),
        kv_width);
    std::size_t payload = CheckedMultiply(CheckedMultiply(live_per_plane, 2),
                                          sizeof(std::int8_t));
    CheckedAdd(
        CheckedMultiply(CheckedMultiply(live_per_plane / kQwenQ8BlockSize, 2),
                        sizeof(std::uint16_t)),
        &payload);
    const std::size_t recurrent_layers =
        config_.num_layers - config_.FullAttentionLayerCount();
    CheckedAdd(CheckedMultiply(
                   CheckedMultiply(recurrent_layers, config_.SsmQkvSize()),
                   CheckedMultiply(config_.ssm_conv_kernel, sizeof(float))),
               &payload);
    CheckedAdd(CheckedMultiply(
                   CheckedMultiply(CheckedMultiply(recurrent_layers,
                                                   config_.ssm_time_step_rank),
                                   config_.ssm_state_size),
                   CheckedMultiply(config_.SsmValueSize(),
                                   QwenRecurrentStateElementBytes(
                                       policy_.recurrent_state_storage))),
               &payload);
    return payload;
  }
  if (valid_context > max_context_)
    throw std::length_error("Qwen snapshot exceeds the context length");
  if (config_.inkling2) {
    return InklingSnapshotBytes(config_, inkling_kv_, valid_context,
                                inkling_window_);
  }
  const auto unused = CheckedMultiply(
      CheckedMultiply(
          CheckedMultiply(config_.FullAttentionLayerCount(),
                          max_context_ - valid_context),
          CheckedMultiply(config_.num_key_value_heads, config_.head_dim)),
      policy_.UsesFp16AttentionKv() ? 2 * sizeof(std::uint16_t)
                                    : 2 * sizeof(float));
  std::size_t state_bytes = GetMemoryUsage().request_state_bytes - unused;
  // A compact snapshot drops every SWA layer's positions before
  // [valid - window); the estimate drops the same bytes the payload drops.
  if (SnapshotSwaCompactEnabled() && !policy_.UsesFp16AttentionKv()) {
    const std::size_t kv_width =
        CheckedMultiply(config_.num_key_value_heads, config_.head_dim);
    std::size_t kept_elements = 0;
    for (std::uint32_t layer = 0; layer < config_.FullAttentionLayerCount();
         ++layer) {
      kept_elements = CheckedSum(
          kept_elements,
          CheckedMultiply(SwaCompactKept(config_, layer, valid_context),
                          kv_width));
    }
    const std::size_t full_elements = CheckedMultiply(
        CheckedMultiply(config_.FullAttentionLayerCount(), valid_context),
        kv_width);
    const std::size_t dropped_bytes =
        CheckedMultiply(full_elements - kept_elements, 2 * sizeof(float));
    if (dropped_bytes > state_bytes) {
      throw std::length_error("Qwen snapshot state smaller than the payload");
    }
    state_bytes -= dropped_bytes;
  }
  // AddAllocation above charges the additive token-major
  // fp16 plane to request_state_bytes, but SaveSnapshot's payload is KV +
  // conv + deltanet only -- RestoreSnapshot rebuilds the fp16 plane by casting
  // the restored fp32 rows. So the estimate outran the payload and every
  // snapshot was skipped with reason=reservation_mismatch, which killed the
  // prompt cache (the repeat leg reported cached_tokens=0 where the base build
  // reports 75). Charge the plane to nobody: it is neither in the payload nor
  // an "unused rows" slice of it.
  if (!policy_.glimmer_fp16_kv) {
    return state_bytes;
  }
  const auto plane_bytes = CheckedMultiply(
      CheckedMultiply(
          CheckedMultiply(config_.FullAttentionLayerCount(), max_context_),
          CheckedMultiply(config_.num_key_value_heads, config_.head_dim)),
      2 * sizeof(std::uint16_t));
  if (plane_bytes > state_bytes) {
    throw std::length_error("Qwen snapshot state smaller than the fp16 plane");
  }
  return state_bytes - plane_bytes;
}

std::unique_ptr<QwenGpuSnapshot> QwenGpuArena::SaveSnapshot(
    std::uint32_t valid_context, const void* conv_source,
    const void* recurrent_source) {
  if (valid_context > max_context_) {
    throw std::length_error("Qwen snapshot exceeds the context length");
  }

  auto snapshot = std::unique_ptr<QwenGpuSnapshot>(new QwenGpuSnapshot());
  if (config_.inkling2) {
    // INKLING2: the chassis KV/SSM planes are null (all loop state lives in
    // d_inkling_kv/d_inkling_conv), so the chassis copies below would throw.
    // Full-slot rows [0, valid) are positional and read straight from the live
    // cache; the rings and conv state are only exact at the frontier, so a
    // boundary capture passes its checkpoint buffers as the sources.
    snapshot->num_layers_ = config_.num_layers;
    snapshot->kv_width_ = config_.num_key_value_heads * config_.head_dim;
    snapshot->max_context_ = max_context_;
    snapshot->valid_context_ = valid_context;
    snapshot->is_inkling_ = true;
    snapshot->inkling_full_slots_ = inkling_kv_.full_slots;
    snapshot->inkling_local_slots_ = inkling_kv_.local_slots;
    snapshot->inkling_window_ = inkling_window_;
    snapshot->inkling_conv_floats_per_slot_ =
        models::inkling2::ConvStateFloats(config_);
    snapshot->inkling_ring_rows_ =
        std::min(valid_context, std::max(inkling_window_, 1U));
    snapshot->payload_bytes_ = InklingSnapshotBytes(
        config_, inkling_kv_, valid_context, inkling_window_);
    const std::size_t row_halves =
        CheckedMultiply(config_.num_key_value_heads, config_.head_dim);
    const std::size_t full_halves = CheckedMultiply(
        CheckedMultiply(static_cast<std::size_t>(inkling_kv_.full_slots),
                        row_halves),
        valid_context);
    // Compact ring: the last min(valid, window) rows per local slot, K block
    // then V block, each block slot-ordinal-major and head-major within the
    // slot (rows of one (slot, head) in ascending position order).
    const std::size_t ring_halves = CheckedMultiply(
        CheckedMultiply(
            CheckedMultiply(static_cast<std::size_t>(inkling_kv_.local_slots),
                            row_halves),
            snapshot->inkling_ring_rows_),
        2);
    const std::size_t conv_floats =
        CheckedMultiply(static_cast<std::size_t>(config_.LoopSlotCount()),
                        snapshot->inkling_conv_floats_per_slot_);
    if (full_halves != 0) {
      ThrowOnHipError(
          hipMalloc(&snapshot->d_inkling_full_,
                    CheckedMultiply(full_halves, 2 * sizeof(std::uint16_t))),
          "failed to allocate inkling2 snapshot full KV");
    }
    if (ring_halves != 0) {
      ThrowOnHipError(
          hipMalloc(&snapshot->d_inkling_ring_,
                    CheckedMultiply(ring_halves, sizeof(std::uint16_t))),
          "failed to allocate inkling2 snapshot ring");
    }
    if (conv_floats != 0) {
      ThrowOnHipError(hipMalloc(&snapshot->d_inkling_conv_,
                                CheckedMultiply(conv_floats, sizeof(float))),
                      "failed to allocate inkling2 snapshot conv state");
    }
    ThrowOnHipError(hipStreamSynchronize(stream),
                    "failed to synchronize inkling2 snapshot capture");
    SnapshotTransfer transfer;
    if (full_halves != 0) {
      // One plane per kind: rows are the slots' head rows, pitched by the
      // live (source) and snapshot (target) row widths. The loop's planes
      // are F16, so every pitch and offset below is in halves.
      const std::size_t rows =
          CheckedMultiply(static_cast<std::size_t>(inkling_kv_.full_slots),
                          config_.num_key_value_heads);
      const std::size_t source_pitch =
          CheckedMultiply(CheckedMultiply(max_context_, config_.head_dim),
                          sizeof(std::uint16_t));
      const std::size_t target_pitch =
          CheckedMultiply(CheckedMultiply(valid_context, config_.head_dim),
                          sizeof(std::uint16_t));
      const std::size_t width = target_pitch;
      const auto* k_full = static_cast<const std::uint8_t*>(
          static_cast<const void*>(d_inkling_kv));
      const auto* v_full =
          k_full + inkling_kv_.full_plane_elements * sizeof(std::uint16_t);
      auto* dst_full = static_cast<std::uint8_t*>(snapshot->d_inkling_full_);
      const std::size_t plane_bytes =
          CheckedMultiply(full_halves, sizeof(std::uint16_t));
      transfer.Copy2D(dst_full, target_pitch, k_full, source_pitch, width, rows,
                      hipMemcpyDeviceToDevice);
      InklingSnapCopy("full-K", plane_bytes, valid_context);
      transfer.Copy2D(dst_full + plane_bytes, target_pitch, v_full,
                      source_pitch, width, rows, hipMemcpyDeviceToDevice);
      InklingSnapCopy("full-V", plane_bytes, valid_context);
    }
    if (ring_halves != 0) {
      const void* ring_source =
          conv_source != nullptr
              ? conv_source
              : static_cast<const void*>(
                    static_cast<const std::uint8_t*>(
                        static_cast<const void*>(d_inkling_kv)) +
                    2 * inkling_kv_.full_plane_elements *
                        sizeof(std::uint16_t));
      if (ring_source == nullptr) {
        throw std::logic_error("inkling2 snapshot has no ring source");
      }
      // Gather the saved span [valid - saved, valid) out of the live
      // full-ring layout (K block then V block; each local slot a head-major
      // plane of `inkling_window_` rows with position p at row p % window;
      // the checkpoint source aliases the same layout). The span wraps the
      // ring at most once, so it is at most two contiguous runs; every
      // (slot, head) row shares one pitch, so one Copy2D moves all slots and
      // heads per run per plane.
      const std::uint32_t saved_rows = snapshot->inkling_ring_rows_;
      const std::uint32_t start = valid_context - saved_rows;
      // The live local planes hold KvLocalPlaneRows(window) = window + one
      // prompt chunk (2048, or 4096 via SUPERROC_INK_PREFILL_CHUNK)
      // rows (the batched prompt pass writes a whole chunk before attending);
      // position p sits at row p % ring_rows. Only the last `window`
      // positions are saved.
      const std::uint32_t ring_rows =
          models::inkling2::KvLocalPlaneRows(inkling_window_);
      const std::uint32_t start_mod = start % ring_rows;
      const std::uint32_t first_rows =
          std::min(saved_rows, ring_rows - start_mod);
      const std::uint32_t second_rows = saved_rows - first_rows;
      const std::size_t row_bytes =
          CheckedMultiply(config_.head_dim, sizeof(std::uint16_t));
      const std::size_t live_pitch = CheckedMultiply(ring_rows, row_bytes);
      const std::size_t compact_pitch = CheckedMultiply(saved_rows, row_bytes);
      const std::size_t slot_head_rows =
          CheckedMultiply(static_cast<std::size_t>(inkling_kv_.local_slots),
                          config_.num_key_value_heads);
      const auto* ring_source_bytes =
          static_cast<const std::uint8_t*>(ring_source);
      auto* ring_dest_bytes =
          static_cast<std::uint8_t*>(snapshot->d_inkling_ring_);
      const std::size_t compact_plane_bytes = CheckedMultiply(
          CheckedMultiply(slot_head_rows, saved_rows), row_bytes);
      const std::size_t live_plane_bytes = CheckedMultiply(
          inkling_kv_.local_plane_elements, sizeof(std::uint16_t));
      for (std::size_t plane = 0; plane < 2; ++plane) {
        const char* plane_name = plane == 0 ? "ring-K" : "ring-V";
        const std::uint8_t* plane_source =
            ring_source_bytes + plane * live_plane_bytes;
        std::uint8_t* plane_dest =
            ring_dest_bytes + plane * compact_plane_bytes;
        const std::size_t first_width = CheckedMultiply(first_rows, row_bytes);
        transfer.Copy2D(plane_dest, compact_pitch,
                        plane_source + start_mod * row_bytes, live_pitch,
                        first_width, slot_head_rows, hipMemcpyDeviceToDevice);
        char run_name[16];
        std::snprintf(run_name, sizeof(run_name), "%s-run0", plane_name);
        InklingSnapCopy(run_name, CheckedMultiply(first_width, slot_head_rows),
                        valid_context);
        if (second_rows != 0) {
          const std::size_t second_width =
              CheckedMultiply(second_rows, row_bytes);
          transfer.Copy2D(plane_dest + first_rows * row_bytes, compact_pitch,
                          plane_source, live_pitch, second_width,
                          slot_head_rows, hipMemcpyDeviceToDevice);
          std::snprintf(run_name, sizeof(run_name), "%s-run1", plane_name);
          InklingSnapCopy(run_name,
                          CheckedMultiply(second_width, slot_head_rows),
                          valid_context);
        }
      }
    }
    if (conv_floats != 0) {
      const void* state_source = recurrent_source != nullptr
                                     ? recurrent_source
                                     : static_cast<const void*>(d_inkling_conv);
      if (state_source == nullptr) {
        throw std::logic_error("inkling2 snapshot has no conv source");
      }
      const std::size_t conv_bytes =
          CheckedMultiply(conv_floats, sizeof(float));
      transfer.Copy(snapshot->d_inkling_conv_, state_source, conv_bytes,
                    hipMemcpyDeviceToDevice);
      InklingSnapCopy("conv", conv_bytes, valid_context);
    }
    return snapshot;
  }
  snapshot->num_layers_ = config_.num_layers;
  snapshot->attention_layers_ = config_.FullAttentionLayerCount();
  snapshot->full_attention_interval_ = config_.full_attention_interval;
  snapshot->kv_width_ = config_.num_key_value_heads * config_.head_dim;
  snapshot->max_context_ = max_context_;
  snapshot->valid_context_ = valid_context;
  snapshot->kv_storage_ = policy_.kv_cache_storage;
  snapshot->recurrent_state_storage_ = policy_.recurrent_state_storage;
  snapshot->kv_elements_per_plane_ = CheckedMultiply(
      CheckedMultiply(snapshot->attention_layers_, valid_context),
      snapshot->kv_width_);
  snapshot->conv_elements_per_layer_ =
      CheckedMultiply(config_.SsmQkvSize(), config_.ssm_conv_kernel);
  snapshot->conv_elements_ =
      CheckedMultiply(config_.num_layers - snapshot->attention_layers_,
                      snapshot->conv_elements_per_layer_);
  snapshot->deltanet_elements_per_layer_ = CheckedMultiply(
      CheckedMultiply(config_.ssm_time_step_rank, config_.ssm_state_size),
      config_.SsmValueSize());
  snapshot->deltanet_elements_ =
      CheckedMultiply(config_.num_layers - snapshot->attention_layers_,
                      snapshot->deltanet_elements_per_layer_);

  // With the compact flag on an FP32 snapshot keeps per SWA layer only
  // the trailing window; kv_elements_per_plane_ keeps full-layout semantics
  // for the unchanged host compact path. The compact path has no int8 arm,
  // so kInt8 snapshots always take the full path below.
  const bool swa_compact = SnapshotSwaCompactEnabled() &&
                           !policy_.UsesFp16AttentionKv() &&
                           !policy_.UsesInt8AttentionKv();
  if (swa_compact) {
    snapshot->compact_swa_ = true;
    snapshot->swa_windows_.reserve(snapshot->attention_layers_);
    snapshot->swa_plane_offsets_.reserve(snapshot->attention_layers_);
    std::size_t plane_bytes = 0;
    for (std::uint32_t layer = 0; layer < snapshot->attention_layers_;
         ++layer) {
      snapshot->swa_windows_.push_back(config_.LayerSwaWindow(layer));
      snapshot->swa_plane_offsets_.push_back(
          static_cast<std::uint64_t>(plane_bytes));
      plane_bytes = CheckedSum(
          plane_bytes,
          CheckedMultiply(
              CheckedMultiply(SwaCompactKept(config_, layer, valid_context),
                              CheckedMultiply(config_.num_key_value_heads,
                                              config_.head_dim)),
              sizeof(float)));
    }
    snapshot->swa_plane_bytes_ = plane_bytes;
  }
  const std::size_t kv_f32_bytes =
      swa_compact ? CheckedMultiply(snapshot->swa_plane_bytes_, 2)
                  : CheckedMultiply(
                        CheckedMultiply(snapshot->kv_elements_per_plane_, 2),
                        sizeof(float));
  const std::size_t kv_f16_bytes =
      CheckedMultiply(CheckedMultiply(snapshot->kv_elements_per_plane_, 2),
                      sizeof(std::uint16_t));
  const std::size_t kv_i8_bytes =
      CheckedMultiply(CheckedMultiply(snapshot->kv_elements_per_plane_, 2),
                      sizeof(std::int8_t));
  const std::size_t kv_scale_bytes = CheckedMultiply(
      CheckedMultiply(snapshot->kv_elements_per_plane_ / kQwenQ8BlockSize, 2),
      sizeof(std::uint16_t));
  const std::size_t conv_bytes =
      CheckedMultiply(snapshot->conv_elements_, sizeof(float));
  const std::size_t deltanet_bytes = CheckedMultiply(
      snapshot->deltanet_elements_,
      QwenRecurrentStateElementBytes(snapshot->recurrent_state_storage_));
  CheckedAdd(policy_.UsesFp16AttentionKv() ? kv_f16_bytes
             : policy_.UsesInt8AttentionKv()
                 ? CheckedSum(kv_i8_bytes, kv_scale_bytes)
                 : kv_f32_bytes,
             &snapshot->payload_bytes_);
  CheckedAdd(conv_bytes, &snapshot->payload_bytes_);
  CheckedAdd(deltanet_bytes, &snapshot->payload_bytes_);

  if (kv_f32_bytes != 0) {
    if (policy_.UsesInt8AttentionKv()) {
      ThrowOnHipError(hipMalloc(&snapshot->d_kv_i8_, kv_i8_bytes),
                      "failed to allocate Qwen int8 snapshot KV");
      ThrowOnHipError(hipMalloc(&snapshot->d_kv_scale_, kv_scale_bytes),
                      "failed to allocate Qwen int8 snapshot scales");
    } else if (policy_.UsesFp16AttentionKv()) {
      ThrowOnHipError(hipMalloc(&snapshot->d_kv_f16_, kv_f16_bytes),
                      "failed to allocate Qwen FP16 snapshot KV");
    } else {
      ThrowOnHipError(hipMalloc(&snapshot->d_kv_f32_, kv_f32_bytes),
                      "failed to allocate Qwen FP32 snapshot KV");
    }
  }
  ThrowOnHipError(hipMalloc(&snapshot->d_ssm_conv_, conv_bytes),
                  "failed to allocate Qwen convolution snapshot");
  ThrowOnHipError(hipMalloc(&snapshot->d_ssm_deltanet_, deltanet_bytes),
                  "failed to allocate Qwen DeltaNet snapshot");

  // The transfer runs on its own stream. Drain state updates queued on the
  // arena stream (rollback, replay) before reading them from the live buffer.
  assert(d_ssm_conv_state == d_ssm_conv_buffers_[live_recurrent_] &&
         d_ssm_deltanet_state == d_ssm_deltanet_buffers_[live_recurrent_]);
  ThrowOnHipError(hipStreamSynchronize(stream),
                  "failed to synchronize Qwen snapshot capture");
  SnapshotTransfer transfer;
  if (kv_f32_bytes != 0) {
    const auto element_bytes =
        policy_.UsesFp16AttentionKv()   ? sizeof(std::uint16_t)
        : policy_.UsesInt8AttentionKv() ? sizeof(std::int8_t)
                                        : sizeof(float);
    // Canonical FP16 KV is token-major; the FP32 reference plane is head-major.
    const auto width =
        policy_.UsesFp16AttentionKv() || policy_.UsesInt8AttentionKv()
            ? snapshot->kv_width_
            : config_.head_dim;
    const auto rows =
        snapshot->attention_layers_ *
        (policy_.UsesFp16AttentionKv() || policy_.UsesInt8AttentionKv()
             ? 1U
             : config_.num_key_value_heads);
    const auto source_pitch =
        CheckedMultiply(CheckedMultiply(max_context_, width), element_bytes);
    const auto target_pitch =
        CheckedMultiply(CheckedMultiply(valid_context, width), element_bytes);
    const auto source_plane = CheckedMultiply(source_pitch, rows);
    const auto target_plane = CheckedMultiply(target_pitch, rows);
    const auto* source = static_cast<const std::uint8_t*>(
        policy_.UsesFp16AttentionKv()   ? d_attention_kv_f16
        : policy_.UsesInt8AttentionKv() ? d_attention_kv_i8
                                        : static_cast<void*>(d_kv_cache));
    auto* destination = static_cast<std::uint8_t*>(
        policy_.UsesFp16AttentionKv()   ? snapshot->d_kv_f16_
        : policy_.UsesInt8AttentionKv() ? snapshot->d_kv_i8_
                                        : snapshot->d_kv_f32_);
    if (swa_compact) {
      // Per layer, copy only positions [valid - kept, valid) into the
      // layer's compact block (full layers keep everything, as today).
      const std::size_t kv_heads = config_.num_key_value_heads;
      const std::size_t row_bytes =
          CheckedMultiply(config_.head_dim, sizeof(float));
      for (std::size_t plane = 0; plane < 2; ++plane) {
        for (std::uint32_t layer = 0; layer < snapshot->attention_layers_;
             ++layer) {
          const std::uint32_t kept =
              SwaCompactKept(config_, layer, valid_context);
          if (kept == 0) {
            continue;
          }
          const std::size_t copy_bytes = CheckedMultiply(kept, row_bytes);
          transfer.Copy2D(
              destination + plane * snapshot->swa_plane_bytes_ +
                  static_cast<std::size_t>(snapshot->swa_plane_offsets_[layer]),
              copy_bytes,
              source + plane * source_plane + layer * kv_heads * source_pitch +
                  (valid_context - kept) * row_bytes,
              source_pitch, copy_bytes, kv_heads, hipMemcpyDeviceToDevice);
        }
      }
    } else {
      for (std::size_t plane = 0; plane < 2; ++plane)
        transfer.Copy2D(destination + plane * target_plane, target_pitch,
                        source + plane * source_plane, source_pitch,
                        target_pitch, rows, hipMemcpyDeviceToDevice);
    }
    if (policy_.UsesInt8AttentionKv()) {
      // Scale planes use the same token-major K-then-V split at one fp16 per
      // 32 elements.
      const auto scale_width = snapshot->kv_width_ / kQwenQ8BlockSize;
      const auto scale_source_pitch = CheckedMultiply(
          CheckedMultiply(max_context_, scale_width), sizeof(std::uint16_t));
      const auto scale_target_pitch = CheckedMultiply(
          CheckedMultiply(valid_context, scale_width), sizeof(std::uint16_t));
      const auto scale_source_plane = CheckedMultiply(scale_source_pitch, rows);
      const auto scale_target_plane = CheckedMultiply(scale_target_pitch, rows);
      for (std::size_t plane = 0; plane < 2; ++plane)
        transfer.Copy2D(static_cast<std::uint8_t*>(snapshot->d_kv_scale_) +
                            plane * scale_target_plane,
                        scale_target_pitch,
                        static_cast<const std::uint8_t*>(d_attention_kv_scale) +
                            plane * scale_source_plane,
                        scale_source_pitch, scale_target_pitch, rows,
                        hipMemcpyDeviceToDevice);
    }
  }
  transfer.Copy(snapshot->d_ssm_conv_,
                conv_source != nullptr ? conv_source : d_ssm_conv_state,
                conv_bytes, hipMemcpyDeviceToDevice);
  transfer.Copy(
      snapshot->d_ssm_deltanet_,
      recurrent_source != nullptr ? recurrent_source : d_ssm_deltanet_state,
      deltanet_bytes, hipMemcpyDeviceToDevice);
  return snapshot;
}

void QwenGpuArena::RestoreSnapshot(const QwenGpuSnapshot& snapshot) {
  if (config_.inkling2 != snapshot.is_inkling_) {
    throw std::invalid_argument("Qwen snapshot does not belong to this arena");
  }
  if (config_.inkling2) {
    // INKLING2: full-slot rows go back to their positions, the rings and conv
    // state are restored whole. Decode positions need no extra counters: the
    // ring index and every position-dependent read derive from the token
    // position the session resumes at (set by the caller).
    if (snapshot.valid_context_ > max_context_ ||
        snapshot.max_context_ != max_context_ ||
        snapshot.inkling_full_slots_ != inkling_kv_.full_slots ||
        snapshot.inkling_local_slots_ != inkling_kv_.local_slots ||
        snapshot.inkling_window_ != inkling_window_ ||
        snapshot.inkling_ring_rows_ !=
            std::min(snapshot.valid_context_,
                     std::max(snapshot.inkling_window_, 1U)) ||
        snapshot.inkling_conv_floats_per_slot_ !=
            models::inkling2::ConvStateFloats(config_) ||
        snapshot.kv_width_ != config_.num_key_value_heads * config_.head_dim) {
      throw std::invalid_argument(
          "inkling2 snapshot is incompatible with the arena");
    }
    Reset();
    const std::size_t row_halves =
        CheckedMultiply(config_.num_key_value_heads, config_.head_dim);
    const std::size_t full_halves = CheckedMultiply(
        CheckedMultiply(static_cast<std::size_t>(inkling_kv_.full_slots),
                        row_halves),
        snapshot.valid_context_);
    const std::size_t ring_halves = CheckedMultiply(
        CheckedMultiply(
            CheckedMultiply(static_cast<std::size_t>(inkling_kv_.local_slots),
                            row_halves),
            snapshot.inkling_ring_rows_),
        2);
    const std::size_t conv_floats =
        CheckedMultiply(static_cast<std::size_t>(config_.LoopSlotCount()),
                        snapshot.inkling_conv_floats_per_slot_);
    if (full_halves != 0) {
      if (snapshot.d_inkling_full_ == nullptr) {
        throw std::invalid_argument("inkling2 snapshot has no full KV");
      }
      const std::size_t rows =
          CheckedMultiply(static_cast<std::size_t>(inkling_kv_.full_slots),
                          config_.num_key_value_heads);
      const std::size_t source_pitch = CheckedMultiply(
          CheckedMultiply(snapshot.valid_context_, config_.head_dim),
          sizeof(std::uint16_t));
      const std::size_t target_pitch =
          CheckedMultiply(CheckedMultiply(max_context_, config_.head_dim),
                          sizeof(std::uint16_t));
      auto* k_full =
          static_cast<std::uint8_t*>(static_cast<void*>(d_inkling_kv));
      auto* v_full =
          k_full + inkling_kv_.full_plane_elements * sizeof(std::uint16_t);
      const auto* src_full =
          static_cast<const std::uint8_t*>(snapshot.d_inkling_full_);
      const std::size_t plane_bytes =
          CheckedMultiply(full_halves, sizeof(std::uint16_t));
      ThrowOnHipError(
          hipMemcpy2DAsync(k_full, target_pitch, src_full, source_pitch,
                           source_pitch, rows, hipMemcpyDeviceToDevice, stream),
          "failed to restore inkling2 full K snapshot");
      ThrowOnHipError(
          hipMemcpy2DAsync(v_full, target_pitch, src_full + plane_bytes,
                           source_pitch, source_pitch, rows,
                           hipMemcpyDeviceToDevice, stream),
          "failed to restore inkling2 full V snapshot");
    }
    if (ring_halves != 0) {
      if (snapshot.d_inkling_ring_ == nullptr) {
        throw std::invalid_argument("inkling2 snapshot has no ring");
      }
      // Scatter the compact span back onto the same ring rows it was
      // gathered from: position p returns to row p % window, so the resumed
      // walk reads bit-identical history. Rows outside the saved span are
      // never read before their positions are overwritten.
      const std::uint32_t saved_rows = snapshot.inkling_ring_rows_;
      const std::uint32_t start = snapshot.valid_context_ - saved_rows;
      // The live local planes hold KvLocalPlaneRows(window) = window + one
      // prompt chunk (2048, or 4096 via SUPERROC_INK_PREFILL_CHUNK)
      // rows (the batched prompt pass writes a whole chunk before attending);
      // position p sits at row p % ring_rows. Only the last `window`
      // positions are saved.
      const std::uint32_t ring_rows =
          models::inkling2::KvLocalPlaneRows(inkling_window_);
      const std::uint32_t start_mod = start % ring_rows;
      const std::uint32_t first_rows =
          std::min(saved_rows, ring_rows - start_mod);
      const std::uint32_t second_rows = saved_rows - first_rows;
      const std::size_t row_bytes =
          CheckedMultiply(config_.head_dim, sizeof(std::uint16_t));
      const std::size_t live_pitch = CheckedMultiply(ring_rows, row_bytes);
      const std::size_t compact_pitch = CheckedMultiply(saved_rows, row_bytes);
      const std::size_t slot_head_rows =
          CheckedMultiply(static_cast<std::size_t>(inkling_kv_.local_slots),
                          config_.num_key_value_heads);
      auto* ring_dest_base =
          static_cast<std::uint8_t*>(static_cast<void*>(d_inkling_kv)) +
          2 * inkling_kv_.full_plane_elements * sizeof(std::uint16_t);
      const auto* ring_source_base =
          static_cast<const std::uint8_t*>(snapshot.d_inkling_ring_);
      const std::size_t compact_plane_bytes = CheckedMultiply(
          CheckedMultiply(slot_head_rows, saved_rows), row_bytes);
      const std::size_t live_plane_bytes = CheckedMultiply(
          inkling_kv_.local_plane_elements, sizeof(std::uint16_t));
      for (std::size_t plane = 0; plane < 2; ++plane) {
        std::uint8_t* plane_dest = ring_dest_base + plane * live_plane_bytes;
        const std::uint8_t* plane_source =
            ring_source_base + plane * compact_plane_bytes;
        ThrowOnHipError(
            hipMemcpy2DAsync(plane_dest + start_mod * row_bytes, live_pitch,
                             plane_source, compact_pitch,
                             CheckedMultiply(first_rows, row_bytes),
                             slot_head_rows, hipMemcpyDeviceToDevice, stream),
            "failed to restore inkling2 ring snapshot");
        if (second_rows != 0) {
          ThrowOnHipError(
              hipMemcpy2DAsync(
                  plane_dest, live_pitch, plane_source + first_rows * row_bytes,
                  compact_pitch, CheckedMultiply(second_rows, row_bytes),
                  slot_head_rows, hipMemcpyDeviceToDevice, stream),
              "failed to restore inkling2 ring snapshot");
        }
      }
    }
    if (conv_floats != 0) {
      if (snapshot.d_inkling_conv_ == nullptr) {
        throw std::invalid_argument("inkling2 snapshot has no conv state");
      }
      ThrowOnHipError(
          hipMemcpyAsync(d_inkling_conv, snapshot.d_inkling_conv_,
                         CheckedMultiply(conv_floats, sizeof(float)),
                         hipMemcpyDeviceToDevice, stream),
          "failed to restore inkling2 conv snapshot");
    }
    ThrowOnHipError(hipStreamSynchronize(stream),
                    "failed to synchronize inkling2 snapshot restore");
    return;
  }
  const std::uint32_t attention_layers = config_.FullAttentionLayerCount();
  const std::uint32_t kv_width = config_.num_key_value_heads * config_.head_dim;
  const std::size_t conv_elements =
      CheckedMultiply(CheckedMultiply(config_.num_layers - attention_layers,
                                      config_.SsmQkvSize()),
                      config_.ssm_conv_kernel);
  const std::size_t deltanet_elements = CheckedMultiply(
      CheckedMultiply(CheckedMultiply(config_.num_layers - attention_layers,
                                      config_.ssm_time_step_rank),
                      config_.ssm_state_size),
      config_.SsmValueSize());
  if (snapshot.valid_context_ > max_context_ ||
      snapshot.attention_layers_ != attention_layers ||
      snapshot.kv_width_ != kv_width || snapshot.max_context_ != max_context_ ||
      snapshot.kv_storage_ != policy_.kv_cache_storage ||
      snapshot.recurrent_state_storage_ != policy_.recurrent_state_storage ||
      snapshot.conv_elements_ != conv_elements ||
      snapshot.deltanet_elements_ != deltanet_elements) {
    throw std::invalid_argument("Qwen snapshot is incompatible with the arena");
  }
  // A compact snapshot is refused when the flag is off or its window
  // list does not match the arena.
  const bool swa_compact = SnapshotSwaCompactEnabled() &&
                           !policy_.UsesFp16AttentionKv() &&
                           !policy_.UsesInt8AttentionKv();
  if (snapshot.compact_swa_ != swa_compact) {
    throw std::invalid_argument(
        "Qwen snapshot compact flag does not match the arena");
  }
  if (swa_compact) {
    if (snapshot.swa_windows_.size() != attention_layers ||
        snapshot.swa_plane_offsets_.size() != attention_layers) {
      throw std::invalid_argument(
          "Qwen compact snapshot window list is invalid");
    }
    for (std::uint32_t layer = 0; layer < attention_layers; ++layer) {
      if (snapshot.swa_windows_[layer] != config_.LayerSwaWindow(layer)) {
        throw std::invalid_argument(
            "Qwen snapshot SWA window list does not match the arena");
      }
    }
  }

  Reset();
  const std::size_t kv_f32_bytes = CheckedMultiply(
      CheckedMultiply(snapshot.kv_elements_per_plane_, 2), sizeof(float));
  if (kv_f32_bytes != 0) {
    const auto element_bytes =
        policy_.UsesFp16AttentionKv()   ? sizeof(std::uint16_t)
        : policy_.UsesInt8AttentionKv() ? sizeof(std::int8_t)
                                        : sizeof(float);
    const auto width =
        policy_.UsesFp16AttentionKv() || policy_.UsesInt8AttentionKv()
            ? kv_width
            : config_.head_dim;
    const auto rows = attention_layers * (policy_.UsesFp16AttentionKv() ||
                                                  policy_.UsesInt8AttentionKv()
                                              ? 1U
                                              : config_.num_key_value_heads);
    const auto source_pitch = CheckedMultiply(
        CheckedMultiply(snapshot.valid_context_, width), element_bytes);
    const auto target_pitch =
        CheckedMultiply(CheckedMultiply(max_context_, width), element_bytes);
    const auto source_plane = CheckedMultiply(source_pitch, rows);
    const auto target_plane = CheckedMultiply(target_pitch, rows);
    const auto* source = static_cast<const std::uint8_t*>(
        policy_.UsesFp16AttentionKv()   ? snapshot.d_kv_f16_
        : policy_.UsesInt8AttentionKv() ? snapshot.d_kv_i8_
                                        : snapshot.d_kv_f32_);
    auto* destination = static_cast<std::uint8_t*>(
        policy_.UsesFp16AttentionKv()   ? d_attention_kv_f16
        : policy_.UsesInt8AttentionKv() ? d_attention_kv_i8
                                        : static_cast<void*>(d_kv_cache));
    if (swa_compact) {
      // Copy each kept window back to its original positions and
      // zero-fill the never-read-again prefix [0, valid - kept). Positions
      // from a future p >= valid read only keys > p - window >= valid - kept.
      const std::size_t kv_heads = config_.num_key_value_heads;
      const std::size_t row_bytes =
          CheckedMultiply(config_.head_dim, sizeof(float));
      for (std::size_t plane = 0; plane < 2; ++plane) {
        for (std::uint32_t layer = 0; layer < attention_layers; ++layer) {
          const std::uint32_t kept =
              SwaCompactKept(config_, layer, snapshot.valid_context_);
          if (kept == 0) {
            continue;
          }
          const std::size_t copy_bytes = CheckedMultiply(kept, row_bytes);
          auto* layer_base = destination + plane * target_plane +
                             layer * kv_heads * target_pitch;
          const auto* block_source =
              source + plane * snapshot.swa_plane_bytes_ +
              static_cast<std::size_t>(snapshot.swa_plane_offsets_[layer]);
          ThrowOnHipError(
              hipMemcpy2DAsync(
                  layer_base + (snapshot.valid_context_ - kept) * row_bytes,
                  target_pitch, block_source, copy_bytes, copy_bytes, kv_heads,
                  hipMemcpyDeviceToDevice, stream),
              "failed to restore Qwen compact KV snapshot");
          if (kept < snapshot.valid_context_) {
            ThrowOnHipError(
                hipMemset2DAsync(layer_base, target_pitch, 0,
                                 (snapshot.valid_context_ - kept) * row_bytes,
                                 kv_heads),
                "failed to clear Qwen compact KV prefix");
          }
        }
      }
    } else {
      for (std::size_t plane = 0; plane < 2; ++plane)
        ThrowOnHipError(
            hipMemcpy2DAsync(destination + plane * target_plane, target_pitch,
                             source + plane * source_plane, source_pitch,
                             source_pitch, rows, hipMemcpyDeviceToDevice,
                             stream),
            "failed to restore Qwen KV snapshot");
      if (policy_.UsesInt8AttentionKv()) {
        const auto scale_width = kv_width / kQwenQ8BlockSize;
        const auto scale_source_pitch = CheckedMultiply(
            CheckedMultiply(snapshot.valid_context_, scale_width),
            sizeof(std::uint16_t));
        const auto scale_target_pitch = CheckedMultiply(
            CheckedMultiply(max_context_, scale_width), sizeof(std::uint16_t));
        const auto scale_source_plane =
            CheckedMultiply(scale_source_pitch, rows);
        const auto scale_target_plane =
            CheckedMultiply(scale_target_pitch, rows);
        for (std::size_t plane = 0; plane < 2; ++plane)
          ThrowOnHipError(
              hipMemcpy2DAsync(
                  static_cast<std::uint8_t*>(d_attention_kv_scale) +
                      plane * scale_target_plane,
                  scale_target_pitch,
                  static_cast<const std::uint8_t*>(snapshot.d_kv_scale_) +
                      plane * scale_source_plane,
                  scale_source_pitch, scale_source_pitch, rows,
                  hipMemcpyDeviceToDevice, stream),
              "failed to restore Qwen KV snapshot scales");
      }
    }
  }
  // Snapshot restored the fp32 reference. Rebuild the fp16 plane's
  // valid rows from it (remaps head-major to token-major).
  if (d_glimmer_kv_f16 != nullptr && d_kv_cache != nullptr) {
    const auto cast = LaunchGlimmerCastKvFp16(
        d_kv_cache, d_glimmer_kv_f16, attention_layers, max_context_,
        config_.num_key_value_heads, config_.head_dim, snapshot.valid_context_,
        stream);
    if (!cast.ok) {
      throw std::runtime_error(
          cast.error != nullptr ? cast.error : "glimmer fp16 kv cast failed");
    }
    glimmer_kv_f16_valid_rows_ = snapshot.valid_context_;
  }
  // K2 int8: snapshot restored the fp32 reference. Requantize the valid rows
  // from it (remaps head-major to token-major).
  if (d_flint_kv8_values != nullptr && d_flint_kv8_scales != nullptr &&
      d_kv_cache != nullptr) {
    const auto q8 = LaunchFlintKv8QuantRange(
        d_kv_cache, d_flint_kv8_values, d_flint_kv8_scales, attention_layers,
        max_context_, config_.num_key_value_heads, config_.head_dim, 0,
        snapshot.valid_context_, stream);
    if (!q8.ok) {
      throw std::runtime_error(
          q8.error != nullptr ? q8.error : "flint int8 kv quant range failed");
    }
  }
  ThrowOnHipError(hipMemcpyAsync(d_ssm_conv_state, snapshot.d_ssm_conv_,
                                 snapshot.conv_elements_ * sizeof(float),
                                 hipMemcpyDeviceToDevice, stream),
                  "failed to restore Qwen convolution snapshot");
  ThrowOnHipError(hipMemcpyAsync(d_ssm_deltanet_state, snapshot.d_ssm_deltanet_,
                                 snapshot.deltanet_elements_ *
                                     QwenRecurrentStateElementBytes(
                                         policy_.recurrent_state_storage),
                                 hipMemcpyDeviceToDevice, stream),
                  "failed to restore Qwen DeltaNet snapshot");
  ThrowOnHipError(hipStreamSynchronize(stream),
                  "failed to synchronize Qwen snapshot restore");
}

void QwenGpuArena::RestoreCompactSnapshot(
    std::span<const std::uint8_t> payload,
    std::uint32_t expected_valid_context) {
  if (config_.inkling2) {
    throw std::invalid_argument(
        "inkling2 compact snapshot restore is not supported");
  }
  const auto layout = ParseCompactSnapshotLayout(payload);
  const std::uint32_t attention_layers = config_.FullAttentionLayerCount();
  const std::uint32_t kv_width = config_.num_key_value_heads * config_.head_dim;
  const std::size_t conv_elements_per_layer =
      CheckedMultiply(config_.SsmQkvSize(), config_.ssm_conv_kernel);
  const std::size_t deltanet_elements_per_layer = CheckedMultiply(
      CheckedMultiply(config_.ssm_time_step_rank, config_.ssm_state_size),
      config_.SsmValueSize());
  const std::size_t recurrent_layers = config_.num_layers - attention_layers;
  const std::size_t conv_elements =
      CheckedMultiply(recurrent_layers, conv_elements_per_layer);
  const std::size_t deltanet_elements =
      CheckedMultiply(recurrent_layers, deltanet_elements_per_layer);
  if (layout.valid_context != expected_valid_context ||
      layout.valid_context > max_context_ ||
      layout.attention_layers != attention_layers ||
      layout.kv_width != kv_width || layout.max_context != max_context_ ||
      layout.kv_storage != policy_.kv_cache_storage ||
      layout.recurrent_state_storage != policy_.recurrent_state_storage ||
      layout.conv_elements != conv_elements ||
      layout.deltanet_elements != deltanet_elements) {
    throw std::invalid_argument(
        "Qwen compact snapshot is incompatible with the arena");
  }

  Reset();
  if (layout.live_kv_bytes_per_plane != 0) {
    const std::size_t kv_element_bytes =
        policy_.UsesFp16AttentionKv()   ? sizeof(std::uint16_t)
        : policy_.UsesInt8AttentionKv() ? sizeof(std::int8_t)
                                        : sizeof(float);
    const auto width =
        policy_.UsesFp16AttentionKv() || policy_.UsesInt8AttentionKv()
            ? kv_width
            : config_.head_dim;
    const auto rows = attention_layers * (policy_.UsesFp16AttentionKv() ||
                                                  policy_.UsesInt8AttentionKv()
                                              ? 1U
                                              : config_.num_key_value_heads);
    const std::size_t destination_pitch =
        CheckedMultiply(CheckedMultiply(max_context_, width), kv_element_bytes);
    const std::size_t source_pitch = layout.live_kv_bytes_per_plane / rows;
    auto* destination = static_cast<std::uint8_t*>(
        policy_.UsesFp16AttentionKv()   ? d_attention_kv_f16
        : policy_.UsesInt8AttentionKv() ? d_attention_kv_i8
                                        : static_cast<void*>(d_kv_cache));
    const std::size_t full_plane_bytes = CheckedMultiply(
        CheckedMultiply(CheckedMultiply(attention_layers, max_context_),
                        kv_width),
        kv_element_bytes);
    ThrowOnHipError(
        hipMemcpy2DAsync(destination, destination_pitch,
                         payload.data() + layout.k_offset, source_pitch,
                         source_pitch, rows, hipMemcpyHostToDevice, stream),
        "failed to restore compact Qwen K cache");
    ThrowOnHipError(
        hipMemcpy2DAsync(destination + full_plane_bytes, destination_pitch,
                         payload.data() + layout.v_offset, source_pitch,
                         source_pitch, rows, hipMemcpyHostToDevice, stream),
        "failed to restore compact Qwen V cache");
    if (policy_.UsesInt8AttentionKv()) {
      const std::size_t scale_destination_pitch = CheckedMultiply(
          CheckedMultiply(max_context_, kv_width / kQwenQ8BlockSize),
          sizeof(std::uint16_t));
      const std::size_t scale_source_pitch =
          layout.live_kv_scale_bytes_per_plane / rows;
      auto* scale_destination =
          static_cast<std::uint8_t*>(d_attention_kv_scale);
      const std::size_t full_scale_plane_bytes = CheckedMultiply(
          CheckedMultiply(CheckedMultiply(attention_layers, max_context_),
                          kv_width / kQwenQ8BlockSize),
          sizeof(std::uint16_t));
      ThrowOnHipError(
          hipMemcpy2DAsync(scale_destination, scale_destination_pitch,
                           payload.data() + layout.k_scale_offset,
                           scale_source_pitch, scale_source_pitch, rows,
                           hipMemcpyHostToDevice, stream),
          "failed to restore compact Qwen K scales");
      ThrowOnHipError(
          hipMemcpy2DAsync(scale_destination + full_scale_plane_bytes,
                           scale_destination_pitch,
                           payload.data() + layout.v_scale_offset,
                           scale_source_pitch, scale_source_pitch, rows,
                           hipMemcpyHostToDevice, stream),
          "failed to restore compact Qwen V scales");
    }
  }
  // Snapshot restored the fp32 reference. Rebuild the fp16 plane's
  // valid rows from it (remaps head-major to token-major).
  if (d_glimmer_kv_f16 != nullptr && d_kv_cache != nullptr) {
    const auto cast =
        LaunchGlimmerCastKvFp16(d_kv_cache, d_glimmer_kv_f16, attention_layers,
                                max_context_, config_.num_key_value_heads,
                                config_.head_dim, layout.valid_context, stream);
    if (!cast.ok) {
      throw std::runtime_error(
          cast.error != nullptr ? cast.error : "glimmer fp16 kv cast failed");
    }
    glimmer_kv_f16_valid_rows_ = layout.valid_context;
  }
  // K2 int8: snapshot restored the fp32 reference. Requantize the valid rows
  // from it (remaps head-major to token-major).
  if (d_flint_kv8_values != nullptr && d_flint_kv8_scales != nullptr &&
      d_kv_cache != nullptr) {
    const auto q8 = LaunchFlintKv8QuantRange(
        d_kv_cache, d_flint_kv8_values, d_flint_kv8_scales, attention_layers,
        max_context_, config_.num_key_value_heads, config_.head_dim, 0,
        layout.valid_context, stream);
    if (!q8.ok) {
      throw std::runtime_error(
          q8.error != nullptr ? q8.error : "flint int8 kv quant range failed");
    }
  }
  if (layout.conv_bytes != 0)
    ThrowOnHipError(
        hipMemcpyAsync(d_ssm_conv_state, payload.data() + layout.conv_offset,
                       layout.conv_bytes, hipMemcpyHostToDevice, stream),
        "failed to restore compact Qwen convolution state");
  if (layout.deltanet_bytes != 0)
    ThrowOnHipError(
        hipMemcpyAsync(d_ssm_deltanet_state,
                       payload.data() + layout.deltanet_offset,
                       layout.deltanet_bytes, hipMemcpyHostToDevice, stream),
        "failed to restore compact Qwen DeltaNet state");
  ThrowOnHipError(hipStreamSynchronize(stream),
                  "failed to synchronize compact Qwen snapshot restore");
}

QwenGpuArena::QwenGpuArena(const core::ModelConfig& config,
                           std::uint32_t max_context,
                           QwenExecutionPolicy policy)
    : config_(config),
      max_context_(std::max(max_context, 1U)),
      max_batch_(std::min(max_context_, kMaxPromptBatch)),
      policy_(policy) {
  try {
    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    HIPBLAS_CHECK(hipblasCreate(&hipblas_handle));
    HIPBLAS_CHECK(hipblasSetStream(hipblas_handle, stream));
    hipblaslt_gemm = std::make_unique<HipblasLtGemm>();

    // INKLING2: the loop keeps its own caches, so the chassis KV planes below
    // are skipped. The conv state starts at zero: a fresh sequence has no
    // convolution history.
    if (config_.inkling2) {
      inkling_window_ = config_.swa_window != 0 ? config_.swa_window : 1;
      inkling_kv_ = models::inkling2::KvGeometryFor(config_, max_context_,
                                                    inkling_window_);
      const std::size_t kv_elements = models::inkling2::KvElements(inkling_kv_);
      // I5A.2: the loop's K/V planes are F16 (element counts unchanged, see
      // inkling2::KvGeometry); decode reads them through the F16 kernels.
      HIP_CHECK(hipMalloc(&d_inkling_kv, kv_elements * sizeof(std::uint16_t)));
      // Opt-in int8 shadow of the full slots only. Same element
      // count as the F16 full plane (one byte per half), K block then V block,
      // plus one float scale per (slot, head, row) per kind.
      if (models::inkling2::Inkling2Kv8FullEnabled()) {
        const std::size_t full_bytes = inkling_kv_.full_plane_elements;
        if (full_bytes != 0) {
          HIP_CHECK(hipMalloc(&d_inkling_kv8,
                              CheckedMultiply(full_bytes, std::size_t{2})));
          HIP_CHECK(hipMemsetAsync(d_inkling_kv8, 0,
                                   CheckedMultiply(full_bytes, std::size_t{2}),
                                   stream));
          const std::size_t slot_scales = CheckedMultiply(
              CheckedMultiply(static_cast<std::size_t>(inkling_kv_.full_slots),
                              config_.num_key_value_heads),
              max_context_);
          HIP_CHECK(hipMalloc(
              &d_inkling_kv8_scales,
              CheckedMultiply(CheckedMultiply(slot_scales, std::size_t{2}),
                              sizeof(float))));
          std::fprintf(stderr,
                       "INK_KV8 full-slot int8 shadow: on (full_slots=%u "
                       "slot_bytes=%zu scale_bytes=%zu)\n",
                       inkling_kv_.full_slots, full_bytes,
                       slot_scales * 2 * sizeof(float));
        }
      }
      const std::size_t conv_elements =
          static_cast<std::size_t>(config_.LoopSlotCount()) *
          models::inkling2::ConvStateFloats(config_);
      HIP_CHECK(hipMalloc(&d_inkling_conv, conv_elements * sizeof(float)));
      HIP_CHECK(hipMemsetAsync(d_inkling_conv, 0, conv_elements * sizeof(float),
                               stream));
      d_inkling_scratch_elements =
          models::inkling2::ScratchElements(config_, max_context_);
      HIP_CHECK(hipMalloc(&d_inkling_scratch,
                          d_inkling_scratch_elements * sizeof(float)));
    }

    const std::size_t hidden_size = config_.hidden_size;
    const std::size_t intermediate_size = config_.intermediate_size;
    const std::size_t vocab_size = config_.vocab_size;
    const std::size_t num_layers = config_.SsmLayerCount();
    const std::size_t num_kv_heads = config_.num_key_value_heads;
    const std::size_t head_dim = config_.head_dim;
    const std::size_t batch = max_batch_;
    const std::size_t attention_size = config_.AttentionSize();
    const std::size_t kv_size = num_kv_heads * head_dim;
    const std::size_t q_projection_size = 2 * attention_size;
    const std::size_t ssm_qkv_size = config_.SsmQkvSize();
    const std::size_t ssm_inner_size = config_.ssm_inner_size;
    const std::size_t recurrent_width =
        std::max(attention_size, ssm_inner_size);
    const std::size_t projection_width =
        std::max(q_projection_size, ssm_qkv_size);
    const std::size_t time_step_rank = config_.ssm_time_step_rank;

    HIP_CHECK(hipMalloc(&d_hidden, batch * hidden_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_normed, batch * hidden_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_q, batch * attention_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_k, batch * kv_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_v, batch * kv_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_attn_out, batch * hidden_size * sizeof(float)));
    HIP_CHECK(
        hipMalloc(&d_ffn_gate, batch * intermediate_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ffn_up, batch * intermediate_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ffn_act, batch * intermediate_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ffn_out, batch * hidden_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ssm_qkv, batch * projection_width * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_conv_out, batch * ssm_qkv_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ssm_gate, batch * recurrent_width * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ssm_out, batch * recurrent_width * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_alpha_buf, batch * time_step_rank * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_beta_buf, batch * time_step_rank * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ssm_kq_scales,
                        batch * config_.ssm_group_count * 3 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ssm_alpha_beta,
                        batch * time_step_rank * 2 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_logits, vocab_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_prompt_tokens, std::max<std::size_t>(batch, 2) *
                                              sizeof(std::uint32_t)));
    HIP_CHECK(
        hipMalloc(&d_target_layer_features, 5 * hidden_size * sizeof(float)));

    const std::size_t scratch_elements =
        batch * std::max<std::size_t>(
                    {intermediate_size, hidden_size, projection_width,
                     ssm_qkv_size + ssm_inner_size + (2 * time_step_rank)});
    HIP_CHECK(
        hipMalloc(&d_scratch_bf16, scratch_elements * sizeof(hip_bfloat16)));
    // The tiled Q8_1 activation layout groups 16 tokens per tile, so size for a
    // batch rounded up to a whole tile. The base layout remains 36 bytes per 32
    // elements; reserve another float per block for the K-quant
    // activation-sum sidecar without changing the Q8 payload or its stride.
    const std::size_t q8_rows = ((batch + 15) / 16) * 16;
    const std::size_t q8_row_elements =
        scratch_elements / std::max<std::size_t>(batch, 1);
    const std::size_t scratch_q8_bytes =
        ((((q8_rows * q8_row_elements) + 31) / 32) * sizeof(float) * 10) +
        4096;  // 36-byte payload + 4-byte sidecar per 32 elems
    HIP_CHECK(hipMalloc(&d_scratch_q8_act, scratch_q8_bytes));
    const std::size_t split_k_elements = detail::DecodeAttentionScratchElements(
        config_.num_attention_heads, config_.head_dim);
    HIP_CHECK(
        hipMalloc(&d_split_k_attention, split_k_elements * sizeof(float)));

    // Weight BF16 scratch: largest per-layer matmul weight in bf16 elements,
    // used by the prefill dequant-to-BF16 then BF16 GEMM path.
    const std::size_t max_weight_elems =
        hidden_size *
        std::max<std::size_t>({q_projection_size, kv_size, attention_size,
                               intermediate_size, ssm_qkv_size, ssm_inner_size,
                               time_step_rank});
    HIP_CHECK(
        hipMalloc(&d_weights_bf16, max_weight_elems * sizeof(hip_bfloat16)));

    // KAT S3/S4: qwen35moe MoE scratch. d_moe_zero_ids is memset once here
    // and never written again, so the shared expert's id stays 0.
    if (config_.is_moe) {
      const std::size_t moe_expert = config_.expert_count;
      const std::size_t moe_used = config_.expert_used_count;
      HIP_CHECK(hipMalloc(&d_moe_logits, batch * moe_expert * sizeof(float)));
      HIP_CHECK(hipMalloc(&d_moe_ids, batch * moe_used * sizeof(int)));
      HIP_CHECK(hipMalloc(&d_moe_weights, batch * moe_used * sizeof(float)));
      HIP_CHECK(hipMalloc(&d_moe_sig, batch * sizeof(float)));
      HIP_CHECK(hipMalloc(&d_moe_zero_ids, batch * sizeof(int)));
      HIP_CHECK(hipMemset(d_moe_zero_ids, 0, batch * sizeof(int)));
      HIP_CHECK(hipMalloc(&d_moe_y, batch * hidden_size * sizeof(float)));
      HIP_CHECK(hipMalloc(&d_moe_shexp_y, batch * hidden_size * sizeof(float)));
    }
    // LFM2 / Flint: split-K decode-attention scratch (n_splits max 128;
    // K3 sweeps SUPERROC_FLINT_SPLITS_FULL up to 128 on the F16 reader).
    // Flint's verify rows keep up to eight rows' partials at once.
    if (config_.lfm2 || config_.flint || config_.llama) {
      const std::size_t splits = config_.flint ? kFlintAttnPartialSplits : 128U;
      HIP_CHECK(
          hipMalloc(&d_lfm2_attn_partial,
                    static_cast<std::size_t>(config_.num_attention_heads) *
                        splits * (head_dim + 2) * sizeof(float)));
    }

    const std::size_t total_kv = GetAttentionKvPlaneElements();
    if (config_.inkling2) {
      // The loop's caches live in d_inkling_kv; the chassis plane count is
      // meaningless here (48 slots, 40 of them ringed).
    } else if (policy_.UsesInt8AttentionKv()) {
      // the int8 plane replaces the f16 plane element for
      // element (K then V); the scale plane holds one fp16 per 32 elements
      // (K then V).
      if (total_kv % kQwenQ8BlockSize != 0) {
        throw std::length_error("Q8 KV plane is not a multiple of 32 elements");
      }
      HIP_CHECK(
          hipMalloc(&d_attention_kv_i8, total_kv * sizeof(std::int8_t) * 2));
      HIP_CHECK(
          hipMalloc(&d_attention_kv_scale,
                    (total_kv / kQwenQ8BlockSize) * sizeof(std::uint16_t) * 2));
    } else if (policy_.UsesFp16AttentionKv()) {
      HIP_CHECK(
          hipMalloc(&d_attention_kv_f16, total_kv * sizeof(std::uint16_t) * 2));
    } else {
      HIP_CHECK(hipMalloc(&d_kv_cache, total_kv * sizeof(float) * 2));
      // Token-major fp16 plane, same element count as the fp32 cache.
      if (policy_.glimmer_fp16_kv) {
        HIP_CHECK(
            hipMalloc(&d_glimmer_kv_f16, total_kv * sizeof(std::uint16_t) * 2));
      }
      // K2 int8: token-major int8 values (2 halves) + float scales, only
      // when the switch is on. Snapshots stay fp32-only; restore requantizes.
      if (config_.flint && FlintKv8DecodeEnabled()) {
        HIP_CHECK(hipMalloc(&d_flint_kv8_values, total_kv * 2));
        const std::size_t scales = CheckedMultiply(
            CheckedMultiply(config_.FullAttentionLayerCount(), max_context_),
            config_.num_key_value_heads);
        HIP_CHECK(hipMalloc(&d_flint_kv8_scales, scales * 2 * sizeof(float)));
      }
    }

    const std::size_t total_conv =
        num_layers * ssm_qkv_size * config_.ssm_conv_kernel;
    // Attention-only models have no SSM. SsmLayerCount() is already 0
    // when every layer is attention; this gate stays null if that changes.
    if (config_.attention_only || total_conv == 0) {
      d_ssm_conv_buffers_[0] = nullptr;
      d_ssm_conv_buffers_[1] = nullptr;
    } else {
      HIP_CHECK(hipMalloc(&d_ssm_conv_buffers_[0], total_conv * sizeof(float)));
    }

    const std::size_t total_deltanet = num_layers * time_step_rank *
                                       config_.ssm_state_size *
                                       config_.SsmValueSize();
    if (config_.attention_only || total_deltanet == 0) {
      d_ssm_deltanet_buffers_[0] = nullptr;
      d_ssm_deltanet_buffers_[1] = nullptr;
    } else {
      HIP_CHECK(hipMalloc(
          &d_ssm_deltanet_buffers_[0],
          total_deltanet *
              QwenRecurrentStateElementBytes(policy_.recurrent_state_storage)));
    }

    Reset();
  } catch (...) {
    FreeAll();
    throw;
  }
}

QwenGpuArena::~QwenGpuArena() {
  FreeAll();
}

QwenGpuScratchView QwenGpuArena::GetScratchView(
    std::size_t batch_size) noexcept {
  const std::size_t batch = std::min<std::size_t>(batch_size, max_batch_);
  const std::size_t hidden = config_.hidden_size;
  const std::size_t attention = config_.AttentionSize();
  const std::size_t kv =
      static_cast<std::size_t>(config_.num_key_value_heads) * config_.head_dim;
  const std::size_t q_projection = 2 * attention;
  const std::size_t ssm_qkv = config_.SsmQkvSize();
  const std::size_t recurrent =
      std::max<std::size_t>(attention, config_.ssm_inner_size);
  const std::size_t projection = std::max<std::size_t>(q_projection, ssm_qkv);
  const std::size_t bf16_scratch =
      batch *
      std::max<std::size_t>({config_.intermediate_size, hidden, projection,
                             ssm_qkv + config_.ssm_inner_size +
                                 (2 * config_.ssm_time_step_rank)});
  const std::size_t split_k = detail::DecodeAttentionScratchElements(
      config_.num_attention_heads, config_.head_dim);
  const std::size_t weight_bf16 =
      hidden * std::max<std::size_t>({q_projection, kv, attention,
                                      config_.intermediate_size, ssm_qkv,
                                      config_.ssm_inner_size,
                                      config_.ssm_time_step_rank});
  return {
      .decode =
          {
              .hidden = {d_hidden, batch * hidden},
              .normed = {d_normed, batch * hidden},
              .logits = {d_logits, config_.vocab_size},
              .bf16 = {static_cast<hip_bfloat16*>(d_scratch_bf16),
                       bf16_scratch},
              .weight_bf16 = {d_weights_bf16, weight_bf16},
              .prompt_tokens = {d_prompt_tokens,
                                std::max<std::size_t>(batch, 2)},
              // d_alpha_buf is reused only after all SSM layers finish.
              // Preserve that exact address while exposing the sampling epoch's
              // uint32 view.
              .sampled_token = {reinterpret_cast<std::uint32_t*>(d_alpha_buf),
                                1},
          },
      .attention =
          {
              .q = {d_q, batch * attention},
              .k = {d_k, batch * kv},
              .v = {d_v, batch * kv},
              .output = {d_attn_out, batch * hidden},
              .split_k = {d_split_k_attention, split_k},
          },
      .ssm =
          {
              .qkv = {d_ssm_qkv, batch * projection},
              .conv_out = {d_conv_out, batch * ssm_qkv},
              .gate = {d_ssm_gate, batch * recurrent},
              .out = {d_ssm_out, batch * recurrent},
              .alpha = {d_alpha_buf, batch * config_.ssm_time_step_rank},
              .beta = {d_beta_buf, batch * config_.ssm_time_step_rank},
          },
      .ffn =
          {
              .gate = {d_ffn_gate, batch * config_.intermediate_size},
              .up = {d_ffn_up, batch * config_.intermediate_size},
              .activation = {d_ffn_act, batch * config_.intermediate_size},
              .out = {d_ffn_out, batch * hidden},
          },
  };
}

void QwenGpuArena::SetTargetLayerCapture(
    std::span<const std::uint32_t> target_layer_ids) {
  if (target_layer_ids.size() > kMaxTargetLayerTaps) {
    throw std::invalid_argument("too many target hidden-layer taps");
  }
  for (const std::uint32_t layer : target_layer_ids) {
    // Inkling 2: tap ids are walk visits of the re-entered core, so
    // they range over the loop slots; LoopSlotCount() itself names the
    // final-norm row. Other families keep physical layer ids.
    const bool in_range = config_.inkling2 ? layer <= config_.LoopSlotCount()
                                           : layer < config_.num_layers;
    if (!in_range) {
      throw std::invalid_argument("target hidden-layer tap is out of range");
    }
  }
  target_layer_ids_.assign(target_layer_ids.begin(), target_layer_ids.end());
}

std::optional<std::size_t> QwenGpuArena::GetTargetLayerCaptureIndex(
    std::uint32_t layer) const noexcept {
  const auto iterator = std::ranges::find(target_layer_ids_, layer);
  if (iterator == target_layer_ids_.end()) {
    return std::nullopt;
  }
  return static_cast<std::size_t>(
      std::distance(target_layer_ids_.begin(), iterator));
}

QwenGpuArena::QwenGpuArena(QwenGpuArena&& other) noexcept
    : config_(other.config_),
      max_context_(other.max_context_),
      max_batch_(other.max_batch_),
      policy_(other.policy_),
      inkling_kv_(other.inkling_kv_),
      inkling_window_(other.inkling_window_),
      target_layer_ids_(std::move(other.target_layer_ids_)) {
  d_hidden = other.d_hidden;
  d_normed = other.d_normed;
  d_q = other.d_q;
  d_k = other.d_k;
  d_v = other.d_v;
  d_attn_out = other.d_attn_out;
  d_ffn_gate = other.d_ffn_gate;
  d_ffn_up = other.d_ffn_up;
  d_ffn_act = other.d_ffn_act;
  d_ffn_out = other.d_ffn_out;
  d_ssm_qkv = other.d_ssm_qkv;
  d_conv_out = other.d_conv_out;
  d_ssm_gate = other.d_ssm_gate;
  d_ssm_out = other.d_ssm_out;
  d_alpha_buf = other.d_alpha_buf;
  d_beta_buf = other.d_beta_buf;
  d_ssm_kq_scales = other.d_ssm_kq_scales;
  d_ssm_alpha_beta = other.d_ssm_alpha_beta;
  d_logits = other.d_logits;
  d_attention_kv_f16 = other.d_attention_kv_f16;
  d_attention_kv_i8 = other.d_attention_kv_i8;
  d_attention_kv_scale = other.d_attention_kv_scale;
  d_kv_cache = other.d_kv_cache;
  d_glimmer_kv_f16 = other.d_glimmer_kv_f16;
  d_flint_kv8_values = other.d_flint_kv8_values;  // K2 int8
  d_flint_kv8_scales = other.d_flint_kv8_scales;  // K2 int8
  d_ssm_conv_state = other.d_ssm_conv_state;
  d_ssm_deltanet_state = other.d_ssm_deltanet_state;
  d_prompt_tokens = other.d_prompt_tokens;
  d_target_layer_features = other.d_target_layer_features;
  stream = other.stream;
  hipblas_handle = other.hipblas_handle;
  hipblaslt_gemm = std::move(other.hipblaslt_gemm);
  d_scratch_bf16 = other.d_scratch_bf16;
  d_scratch_q8_act = other.d_scratch_q8_act;
  d_split_k_attention = other.d_split_k_attention;
  d_weights_bf16 = other.d_weights_bf16;
  d_moe_logits = other.d_moe_logits;
  d_lfm2_attn_partial = other.d_lfm2_attn_partial;
  d_flint_router_f16 = other.d_flint_router_f16;
  d_flint_f16_scratch = other.d_flint_f16_scratch;
  flint_f16_scratch_elems = other.flint_f16_scratch_elems;
  flint_cast_src = other.flint_cast_src;
  flint_cast_batch = other.flint_cast_batch;
  flint_cast_elems = other.flint_cast_elems;
  flint_cast_valid = other.flint_cast_valid;
  flint_side_stream = other.flint_side_stream;
  for (int i = 0; i < 4; ++i)
    flint_side_event[i] = other.flint_side_event[i];
  d_flint_side_scratch = other.d_flint_side_scratch;
  flint_side_scratch_elems = other.flint_side_scratch_elems;
  d_flint_check = other.d_flint_check;
  d_moe_ids = other.d_moe_ids;
  d_moe_weights = other.d_moe_weights;
  d_moe_sig = other.d_moe_sig;
  d_moe_zero_ids = other.d_moe_zero_ids;
  d_moe_y = other.d_moe_y;
  d_moe_shexp_y = other.d_moe_shexp_y;
  d_moe_slot_y = other.d_moe_slot_y;
  d_moe_gate_e = other.d_moe_gate_e;
  d_moe_up_e = other.d_moe_up_e;
  d_moe_shexp_h = other.d_moe_shexp_h;
  d_moe_shexp_gate = other.d_moe_shexp_gate;
  d_moe_shexp_act = other.d_moe_shexp_act;
  d_inkling_kv = other.d_inkling_kv;
  d_inkling_conv = other.d_inkling_conv;
  d_inkling_scratch = other.d_inkling_scratch;
  d_inkling_scratch_elements = other.d_inkling_scratch_elements;
  d_inkling_kv8 = other.d_inkling_kv8;
  d_inkling_kv8_scales = other.d_inkling_kv8_scales;
  inkling_kv8_rows = other.inkling_kv8_rows;
  d_ssm_conv_buffers_ = other.d_ssm_conv_buffers_;
  d_ssm_deltanet_buffers_ = other.d_ssm_deltanet_buffers_;
  live_recurrent_ = other.live_recurrent_;
  saved_recurrent_ = other.saved_recurrent_;
  source_recurrent_ = other.source_recurrent_;
  d_ssm_replay_qkv_ = other.d_ssm_replay_qkv_;
  d_ssm_replay_alpha_ = other.d_ssm_replay_alpha_;
  d_ssm_replay_beta_ = other.d_ssm_replay_beta_;
  d_ssm_replay_enabled_ = other.d_ssm_replay_enabled_;
  saved_context_ = other.saved_context_;
  glimmer_kv_f16_valid_rows_ = other.glimmer_kv_f16_valid_rows_;
  replay_last_position_ = other.replay_last_position_;
  replay_captured_positions_ = other.replay_captured_positions_;
  has_saved_state_ = other.has_saved_state_;
  replay_capture_active_ = other.replay_capture_active_;

  other.d_hidden = nullptr;
  other.d_normed = nullptr;
  other.d_q = nullptr;
  other.d_k = nullptr;
  other.d_v = nullptr;
  other.d_attn_out = nullptr;
  other.d_ffn_gate = nullptr;
  other.d_ffn_up = nullptr;
  other.d_ffn_act = nullptr;
  other.d_ffn_out = nullptr;
  other.d_ssm_qkv = nullptr;
  other.d_conv_out = nullptr;
  other.d_ssm_gate = nullptr;
  other.d_ssm_out = nullptr;
  other.d_alpha_buf = nullptr;
  other.d_beta_buf = nullptr;
  other.d_ssm_kq_scales = nullptr;
  other.d_ssm_alpha_beta = nullptr;
  other.d_logits = nullptr;
  other.d_attention_kv_f16 = nullptr;
  other.d_attention_kv_i8 = nullptr;
  other.d_attention_kv_scale = nullptr;
  other.d_kv_cache = nullptr;
  other.d_glimmer_kv_f16 = nullptr;
  other.d_flint_kv8_values = nullptr;  // K2 int8
  other.d_flint_kv8_scales = nullptr;  // K2 int8
  other.d_ssm_conv_state = nullptr;
  other.d_ssm_deltanet_state = nullptr;
  other.d_prompt_tokens = nullptr;
  other.d_target_layer_features = nullptr;
  other.stream = nullptr;
  other.hipblas_handle = nullptr;
  other.d_scratch_bf16 = nullptr;
  other.d_scratch_q8_act = nullptr;
  other.d_split_k_attention = nullptr;
  other.d_weights_bf16 = nullptr;
  other.d_moe_logits = nullptr;
  other.d_lfm2_attn_partial = nullptr;
  other.d_flint_router_f16 = nullptr;
  other.d_flint_f16_scratch = nullptr;
  other.flint_f16_scratch_elems = 0;
  other.flint_cast_src = nullptr;
  other.flint_cast_batch = 0;
  other.flint_cast_elems = 0;
  other.flint_cast_valid = false;
  other.flint_side_stream = nullptr;
  for (int i = 0; i < 4; ++i)
    other.flint_side_event[i] = nullptr;
  other.d_flint_side_scratch = nullptr;
  other.flint_side_scratch_elems = 0;
  other.d_flint_check = nullptr;
  other.d_moe_ids = nullptr;
  other.d_moe_weights = nullptr;
  other.d_moe_sig = nullptr;
  other.d_moe_zero_ids = nullptr;
  other.d_moe_y = nullptr;
  other.d_moe_shexp_y = nullptr;
  other.d_moe_slot_y = nullptr;
  other.d_moe_gate_e = nullptr;
  other.d_moe_up_e = nullptr;
  other.d_moe_shexp_h = nullptr;
  other.d_moe_shexp_gate = nullptr;
  other.d_moe_shexp_act = nullptr;
  other.d_inkling_kv = nullptr;
  other.d_inkling_conv = nullptr;
  other.d_inkling_scratch = nullptr;
  other.d_inkling_scratch_elements = 0;
  other.d_inkling_kv8 = nullptr;
  other.d_inkling_kv8_scales = nullptr;
  other.inkling_kv8_rows.fill(0);
  other.d_ssm_conv_buffers_ = {};
  other.d_ssm_deltanet_buffers_ = {};
  other.live_recurrent_ = 0;
  other.saved_recurrent_ = 0;
  other.source_recurrent_ = 0;
  other.d_ssm_replay_qkv_ = nullptr;
  other.d_ssm_replay_alpha_ = nullptr;
  other.d_ssm_replay_beta_ = nullptr;
  other.d_ssm_replay_enabled_ = nullptr;
  other.saved_context_ = 0;
  other.glimmer_kv_f16_valid_rows_ = 0;
  other.replay_last_position_ = 0;
  other.replay_captured_positions_ = 0;
  other.has_saved_state_ = false;
  other.replay_capture_active_ = false;
}

QwenGpuArena& QwenGpuArena::operator=(QwenGpuArena&& other) noexcept {
  if (this != &other) {
    FreeAll();
    config_ = other.config_;
    max_context_ = other.max_context_;
    max_batch_ = other.max_batch_;
    policy_ = other.policy_;
    inkling_kv_ = other.inkling_kv_;
    inkling_window_ = other.inkling_window_;
    target_layer_ids_ = std::move(other.target_layer_ids_);
    d_hidden = other.d_hidden;
    d_normed = other.d_normed;
    d_q = other.d_q;
    d_k = other.d_k;
    d_v = other.d_v;
    d_attn_out = other.d_attn_out;
    d_ffn_gate = other.d_ffn_gate;
    d_ffn_up = other.d_ffn_up;
    d_ffn_act = other.d_ffn_act;
    d_ffn_out = other.d_ffn_out;
    d_ssm_qkv = other.d_ssm_qkv;
    d_conv_out = other.d_conv_out;
    d_ssm_gate = other.d_ssm_gate;
    d_ssm_out = other.d_ssm_out;
    d_alpha_buf = other.d_alpha_buf;
    d_beta_buf = other.d_beta_buf;
    d_ssm_kq_scales = other.d_ssm_kq_scales;
    d_ssm_alpha_beta = other.d_ssm_alpha_beta;
    d_logits = other.d_logits;
    d_attention_kv_f16 = other.d_attention_kv_f16;
    d_attention_kv_i8 = other.d_attention_kv_i8;
    d_attention_kv_scale = other.d_attention_kv_scale;
    d_kv_cache = other.d_kv_cache;
    d_glimmer_kv_f16 = other.d_glimmer_kv_f16;
    d_flint_kv8_values = other.d_flint_kv8_values;  // K2 int8
    d_flint_kv8_scales = other.d_flint_kv8_scales;  // K2 int8
    d_ssm_conv_state = other.d_ssm_conv_state;
    d_ssm_deltanet_state = other.d_ssm_deltanet_state;
    d_prompt_tokens = other.d_prompt_tokens;
    d_target_layer_features = other.d_target_layer_features;
    stream = other.stream;
    hipblas_handle = other.hipblas_handle;
    hipblaslt_gemm = std::move(other.hipblaslt_gemm);
    d_scratch_bf16 = other.d_scratch_bf16;
    d_scratch_q8_act = other.d_scratch_q8_act;
    d_split_k_attention = other.d_split_k_attention;
    d_weights_bf16 = other.d_weights_bf16;
    d_moe_logits = other.d_moe_logits;
    d_lfm2_attn_partial = other.d_lfm2_attn_partial;
    d_flint_router_f16 = other.d_flint_router_f16;
    d_flint_f16_scratch = other.d_flint_f16_scratch;
    flint_f16_scratch_elems = other.flint_f16_scratch_elems;
    flint_cast_src = other.flint_cast_src;
    flint_cast_batch = other.flint_cast_batch;
    flint_cast_elems = other.flint_cast_elems;
    flint_cast_valid = other.flint_cast_valid;
    flint_side_stream = other.flint_side_stream;
    for (int i = 0; i < 4; ++i)
      flint_side_event[i] = other.flint_side_event[i];
    d_flint_side_scratch = other.d_flint_side_scratch;
    flint_side_scratch_elems = other.flint_side_scratch_elems;
    d_flint_check = other.d_flint_check;
    d_moe_ids = other.d_moe_ids;
    d_moe_weights = other.d_moe_weights;
    d_moe_sig = other.d_moe_sig;
    d_moe_zero_ids = other.d_moe_zero_ids;
    d_moe_y = other.d_moe_y;
    d_moe_shexp_y = other.d_moe_shexp_y;
    d_moe_slot_y = other.d_moe_slot_y;
    d_moe_gate_e = other.d_moe_gate_e;
    d_moe_up_e = other.d_moe_up_e;
    d_moe_shexp_h = other.d_moe_shexp_h;
    d_moe_shexp_gate = other.d_moe_shexp_gate;
    d_moe_shexp_act = other.d_moe_shexp_act;
    d_inkling_kv = other.d_inkling_kv;
    d_inkling_conv = other.d_inkling_conv;
    d_inkling_scratch = other.d_inkling_scratch;
    d_inkling_scratch_elements = other.d_inkling_scratch_elements;
    d_inkling_kv8 = other.d_inkling_kv8;
    d_inkling_kv8_scales = other.d_inkling_kv8_scales;
    inkling_kv8_rows = other.inkling_kv8_rows;
    d_ssm_conv_buffers_ = other.d_ssm_conv_buffers_;
    d_ssm_deltanet_buffers_ = other.d_ssm_deltanet_buffers_;
    live_recurrent_ = other.live_recurrent_;
    saved_recurrent_ = other.saved_recurrent_;
    source_recurrent_ = other.source_recurrent_;
    d_ssm_replay_qkv_ = other.d_ssm_replay_qkv_;
    d_ssm_replay_alpha_ = other.d_ssm_replay_alpha_;
    d_ssm_replay_beta_ = other.d_ssm_replay_beta_;
    d_ssm_replay_enabled_ = other.d_ssm_replay_enabled_;
    saved_context_ = other.saved_context_;
    glimmer_kv_f16_valid_rows_ = other.glimmer_kv_f16_valid_rows_;
    replay_last_position_ = other.replay_last_position_;
    replay_captured_positions_ = other.replay_captured_positions_;
    has_saved_state_ = other.has_saved_state_;
    replay_capture_active_ = other.replay_capture_active_;

    other.d_hidden = nullptr;
    other.d_normed = nullptr;
    other.d_q = nullptr;
    other.d_k = nullptr;
    other.d_v = nullptr;
    other.d_attn_out = nullptr;
    other.d_ffn_gate = nullptr;
    other.d_ffn_up = nullptr;
    other.d_ffn_act = nullptr;
    other.d_ffn_out = nullptr;
    other.d_ssm_qkv = nullptr;
    other.d_conv_out = nullptr;
    other.d_ssm_gate = nullptr;
    other.d_ssm_out = nullptr;
    other.d_alpha_buf = nullptr;
    other.d_beta_buf = nullptr;
    other.d_ssm_kq_scales = nullptr;
    other.d_ssm_alpha_beta = nullptr;
    other.d_logits = nullptr;
    other.d_attention_kv_f16 = nullptr;
    other.d_attention_kv_i8 = nullptr;
    other.d_attention_kv_scale = nullptr;
    other.d_kv_cache = nullptr;
    other.d_glimmer_kv_f16 = nullptr;
    other.d_flint_kv8_values = nullptr;  // K2 int8
    other.d_flint_kv8_scales = nullptr;  // K2 int8
    other.d_ssm_conv_state = nullptr;
    other.d_ssm_deltanet_state = nullptr;
    other.d_prompt_tokens = nullptr;
    other.d_target_layer_features = nullptr;
    other.stream = nullptr;
    other.hipblas_handle = nullptr;
    other.d_scratch_bf16 = nullptr;
    other.d_scratch_q8_act = nullptr;
    other.d_split_k_attention = nullptr;
    other.d_weights_bf16 = nullptr;
    other.d_moe_logits = nullptr;
    other.d_lfm2_attn_partial = nullptr;
    other.d_flint_router_f16 = nullptr;
    other.d_flint_f16_scratch = nullptr;
    other.flint_f16_scratch_elems = 0;
    other.flint_cast_src = nullptr;
    other.flint_cast_batch = 0;
    other.flint_cast_elems = 0;
    other.flint_cast_valid = false;
    other.flint_side_stream = nullptr;
    for (int i = 0; i < 4; ++i)
      other.flint_side_event[i] = nullptr;
    other.d_flint_side_scratch = nullptr;
    other.flint_side_scratch_elems = 0;
    other.d_flint_check = nullptr;
    other.d_moe_ids = nullptr;
    other.d_moe_weights = nullptr;
    other.d_moe_sig = nullptr;
    other.d_moe_zero_ids = nullptr;
    other.d_moe_y = nullptr;
    other.d_moe_shexp_y = nullptr;
    other.d_moe_slot_y = nullptr;
    other.d_moe_gate_e = nullptr;
    other.d_moe_up_e = nullptr;
    other.d_moe_shexp_h = nullptr;
    other.d_moe_shexp_gate = nullptr;
    other.d_moe_shexp_act = nullptr;
    other.d_inkling_kv = nullptr;
    other.d_inkling_conv = nullptr;
    other.d_inkling_scratch = nullptr;
    other.d_inkling_scratch_elements = 0;
    other.d_inkling_kv8 = nullptr;
    other.d_inkling_kv8_scales = nullptr;
    other.inkling_kv8_rows.fill(0);
    other.d_ssm_conv_buffers_ = {};
    other.d_ssm_deltanet_buffers_ = {};
    other.live_recurrent_ = 0;
    other.saved_recurrent_ = 0;
    other.source_recurrent_ = 0;
    other.d_ssm_replay_qkv_ = nullptr;
    other.d_ssm_replay_alpha_ = nullptr;
    other.d_ssm_replay_beta_ = nullptr;
    other.d_ssm_replay_enabled_ = nullptr;
    other.saved_context_ = 0;
    other.glimmer_kv_f16_valid_rows_ = 0;
    other.replay_last_position_ = 0;
    other.replay_captured_positions_ = 0;
    other.has_saved_state_ = false;
    other.replay_capture_active_ = false;
  }
  return *this;
}

void QwenGpuArena::Reset() {
  const std::size_t num_layers = config_.SsmLayerCount();
  const std::size_t total_conv =
      num_layers * config_.SsmQkvSize() * config_.ssm_conv_kernel;
  const std::size_t total_deltanet = num_layers * config_.ssm_time_step_rank *
                                     config_.ssm_state_size *
                                     config_.SsmValueSize();

  // Buffer 0 becomes the live state again; whatever buffer 1 holds is fully
  // overwritten before it is read.
  live_recurrent_ = 0;
  saved_recurrent_ = 0;
  source_recurrent_ = 0;
  SyncLivePointers();

  // Attention only reads positions through the current token. Prefill/decode
  // writes those rows before use; clearing reserved future KV adds O(capacity)
  // work to every short conversation and snapshot restore.
  if (d_ssm_conv_state != nullptr) {
    HIP_CHECK(hipMemsetAsync(d_ssm_conv_state, 0, total_conv * sizeof(float),
                             stream));
  }
  if (d_inkling_conv != nullptr) {
    // A fresh sequence has no convolution history in any of its slots.
    HIP_CHECK(hipMemsetAsync(d_inkling_conv, 0,
                             static_cast<std::size_t>(config_.LoopSlotCount()) *
                                 models::inkling2::ConvStateFloats(config_) *
                                 sizeof(float),
                             stream));
  }
  if (d_ssm_deltanet_state != nullptr) {
    HIP_CHECK(hipMemsetAsync(
        d_ssm_deltanet_state, 0,
        total_deltanet *
            QwenRecurrentStateElementBytes(policy_.recurrent_state_storage),
        stream));
  }
  DisableSsmReplayCapture();
  saved_context_ = 0;
  glimmer_kv_f16_valid_rows_ = 0;
  replay_last_position_ = 0;
  replay_captured_positions_ = 0;
  has_saved_state_ = false;
  // A fresh sequence (new request, snapshot restore, compact
  // restore all funnel through Reset) invalidates the int8 shadow; the lazy
  // catch-up re-quantizes the rows a later V6 launch reads.
  inkling_kv8_rows.fill(0);
}

void QwenGpuArena::FreeAll() noexcept {
  if (d_hidden != nullptr)
    LogCleanupError(hipFree(d_hidden));
  if (d_normed != nullptr)
    LogCleanupError(hipFree(d_normed));
  if (d_q != nullptr)
    LogCleanupError(hipFree(d_q));
  if (d_k != nullptr)
    LogCleanupError(hipFree(d_k));
  if (d_v != nullptr)
    LogCleanupError(hipFree(d_v));
  if (d_attn_out != nullptr)
    LogCleanupError(hipFree(d_attn_out));
  if (d_ffn_gate != nullptr)
    LogCleanupError(hipFree(d_ffn_gate));
  if (d_ffn_up != nullptr)
    LogCleanupError(hipFree(d_ffn_up));
  if (d_ffn_act != nullptr)
    LogCleanupError(hipFree(d_ffn_act));
  if (d_ffn_out != nullptr)
    LogCleanupError(hipFree(d_ffn_out));
  if (d_ssm_qkv != nullptr)
    LogCleanupError(hipFree(d_ssm_qkv));
  if (d_conv_out != nullptr)
    LogCleanupError(hipFree(d_conv_out));
  if (d_ssm_gate != nullptr)
    LogCleanupError(hipFree(d_ssm_gate));
  if (d_ssm_out != nullptr)
    LogCleanupError(hipFree(d_ssm_out));
  if (d_alpha_buf != nullptr)
    LogCleanupError(hipFree(d_alpha_buf));
  if (d_beta_buf != nullptr)
    LogCleanupError(hipFree(d_beta_buf));
  if (d_ssm_kq_scales != nullptr)
    LogCleanupError(hipFree(d_ssm_kq_scales));
  if (d_ssm_alpha_beta != nullptr)
    LogCleanupError(hipFree(d_ssm_alpha_beta));
  if (d_logits != nullptr)
    LogCleanupError(hipFree(d_logits));
  if (d_attention_kv_f16 != nullptr)
    LogCleanupError(hipFree(d_attention_kv_f16));
  if (d_attention_kv_i8 != nullptr)
    LogCleanupError(hipFree(d_attention_kv_i8));
  if (d_attention_kv_scale != nullptr)
    LogCleanupError(hipFree(d_attention_kv_scale));
  if (d_target_layer_features != nullptr) {
    LogCleanupError(hipFree(d_target_layer_features));
    d_target_layer_features = nullptr;
  }
  if (d_kv_cache != nullptr)
    LogCleanupError(hipFree(d_kv_cache));
  if (d_inkling_kv != nullptr)
    LogCleanupError(hipFree(d_inkling_kv));
  if (d_inkling_conv != nullptr)
    LogCleanupError(hipFree(d_inkling_conv));
  if (d_inkling_scratch != nullptr)
    LogCleanupError(hipFree(d_inkling_scratch));
  if (d_inkling_kv8 != nullptr)
    LogCleanupError(hipFree(d_inkling_kv8));
  if (d_inkling_kv8_scales != nullptr)
    LogCleanupError(hipFree(d_inkling_kv8_scales));
  // Free the additive fp16 plane.
  if (d_glimmer_kv_f16 != nullptr)
    LogCleanupError(hipFree(d_glimmer_kv_f16));
  // K2 int8: free the additive int8 plane.
  if (d_flint_kv8_values != nullptr)
    LogCleanupError(hipFree(d_flint_kv8_values));
  if (d_flint_kv8_scales != nullptr)
    LogCleanupError(hipFree(d_flint_kv8_scales));
  for (float* buffer : d_ssm_conv_buffers_)
    if (buffer != nullptr)
      LogCleanupError(hipFree(buffer));
  for (void* buffer : d_ssm_deltanet_buffers_)
    if (buffer != nullptr)
      LogCleanupError(hipFree(buffer));
  if (d_prompt_tokens != nullptr)
    LogCleanupError(hipFree(d_prompt_tokens));
  if (d_scratch_bf16 != nullptr)
    LogCleanupError(hipFree(d_scratch_bf16));
  if (d_scratch_q8_act != nullptr)
    LogCleanupError(hipFree(d_scratch_q8_act));
  if (d_split_k_attention != nullptr)
    LogCleanupError(hipFree(d_split_k_attention));
  if (d_weights_bf16 != nullptr)
    LogCleanupError(hipFree(d_weights_bf16));
  LogCleanupError(hipFree(d_moe_logits));
  LogCleanupError(hipFree(d_lfm2_attn_partial));
  LogCleanupError(hipFree(d_flint_router_f16));
  LogCleanupError(hipFree(d_moe_ids));
  LogCleanupError(hipFree(d_moe_weights));
  LogCleanupError(hipFree(d_moe_sig));
  LogCleanupError(hipFree(d_moe_zero_ids));
  LogCleanupError(hipFree(d_moe_y));
  LogCleanupError(hipFree(d_moe_shexp_y));
  LogCleanupError(hipFree(d_moe_slot_y));
  LogCleanupError(hipFree(d_moe_gate_e));
  LogCleanupError(hipFree(d_moe_up_e));
  LogCleanupError(hipFree(d_moe_shexp_h));
  LogCleanupError(hipFree(d_moe_shexp_gate));
  LogCleanupError(hipFree(d_moe_shexp_act));
  // Per-session Flint prompt-path scratch.
  if (d_flint_f16_scratch != nullptr)
    LogCleanupError(hipFree(d_flint_f16_scratch));
  if (d_flint_side_scratch != nullptr)
    LogCleanupError(hipFree(d_flint_side_scratch));
  if (d_flint_check != nullptr)
    LogCleanupError(hipFree(d_flint_check));
  for (int i = 0; i < 4; ++i) {
    if (flint_side_event[i] != nullptr)
      LogCleanupError(hipEventDestroy(flint_side_event[i]));
  }
  if (flint_side_stream != nullptr)
    LogCleanupError(hipStreamDestroy(flint_side_stream));
  if (d_ssm_replay_qkv_ != nullptr)
    LogCleanupError(hipFree(d_ssm_replay_qkv_));
  if (d_ssm_replay_alpha_ != nullptr)
    LogCleanupError(hipFree(d_ssm_replay_alpha_));
  if (d_ssm_replay_beta_ != nullptr)
    LogCleanupError(hipFree(d_ssm_replay_beta_));
  if (d_ssm_replay_enabled_ != nullptr)
    LogCleanupError(hipFree(d_ssm_replay_enabled_));
  if (hipblas_handle != nullptr)
    LogCleanupError(hipblasDestroy(hipblas_handle));
  hipblaslt_gemm.reset();
  if (stream != nullptr)
    LogCleanupError(hipStreamDestroy(stream));

  d_hidden = nullptr;
  d_normed = nullptr;
  d_q = nullptr;
  d_k = nullptr;
  d_v = nullptr;
  d_attn_out = nullptr;
  d_ffn_gate = nullptr;
  d_ffn_up = nullptr;
  d_ffn_act = nullptr;
  d_ffn_out = nullptr;
  d_ssm_qkv = nullptr;
  d_conv_out = nullptr;
  d_ssm_gate = nullptr;
  d_ssm_out = nullptr;
  d_alpha_buf = nullptr;
  d_beta_buf = nullptr;
  d_ssm_kq_scales = nullptr;
  d_ssm_alpha_beta = nullptr;
  d_logits = nullptr;
  d_attention_kv_f16 = nullptr;
  d_kv_cache = nullptr;
  d_glimmer_kv_f16 = nullptr;
  d_inkling_kv = nullptr;
  d_inkling_conv = nullptr;
  d_inkling_scratch = nullptr;
  d_inkling_scratch_elements = 0;
  d_flint_kv8_values = nullptr;  // K2 int8
  d_flint_kv8_scales = nullptr;  // K2 int8
  d_ssm_conv_state = nullptr;
  d_ssm_deltanet_state = nullptr;
  d_prompt_tokens = nullptr;
  d_scratch_bf16 = nullptr;
  d_scratch_q8_act = nullptr;
  d_split_k_attention = nullptr;
  d_weights_bf16 = nullptr;
  d_flint_f16_scratch = nullptr;
  flint_f16_scratch_elems = 0;
  flint_cast_src = nullptr;
  flint_cast_batch = 0;
  flint_cast_elems = 0;
  flint_cast_valid = false;
  flint_side_stream = nullptr;
  for (int i = 0; i < 4; ++i)
    flint_side_event[i] = nullptr;
  d_flint_side_scratch = nullptr;
  flint_side_scratch_elems = 0;
  d_flint_check = nullptr;
  d_ssm_conv_buffers_ = {};
  d_ssm_deltanet_buffers_ = {};
  live_recurrent_ = 0;
  saved_recurrent_ = 0;
  source_recurrent_ = 0;
  d_ssm_replay_qkv_ = nullptr;
  d_ssm_replay_alpha_ = nullptr;
  d_ssm_replay_beta_ = nullptr;
  d_ssm_replay_enabled_ = nullptr;
  saved_context_ = 0;
  replay_last_position_ = 0;
  replay_captured_positions_ = 0;
  has_saved_state_ = false;
  replay_capture_active_ = false;
  hipblas_handle = nullptr;
  stream = nullptr;
}

void QwenGpuArena::SnapVerifyStage(const char* tag, std::uint32_t layer,
                                   const float* device,
                                   std::size_t floats_per_row,
                                   std::size_t rows) {
  if (!detail::VerifyDebugEnabled()) {
    return;
  }
  // Bound the snapshot buffer; further stages are
  // dropped with one warning instead of growing it without limit.
  const std::size_t stage_bytes = floats_per_row * rows * sizeof(float);
  if (verify_debug_bytes_ + stage_bytes > detail::VerifyDebugMaxBytes()) {
    static bool warned = false;
    if (!warned) {
      warned = true;
      std::fprintf(stderr,
                   "SUPERROC_VERIFY_DEBUG: snapshot cap %zu bytes exceeded at "
                   "stage %s layer %u; further stages dropped\n",
                   detail::VerifyDebugMaxBytes(), tag, layer);
    }
    return;
  }
  detail::VerifyDebugStage stage;
  stage.tag = tag;
  stage.layer = layer;
  stage.floats_per_row = floats_per_row;
  stage.row_count = rows;
  stage.data.resize(floats_per_row * rows);
  if (!stage.data.empty()) {
    HIP_CHECK(hipMemcpyAsync(stage.data.data(), device,
                             stage.data.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
  }
  verify_debug_bytes_ += stage_bytes;
  verify_debug_.push_back(std::move(stage));
}

void QwenGpuArena::ClearVerifyDebug() {
  verify_debug_.clear();
  verify_debug_bytes_ = 0;
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
