#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "src/core/cache_timeline.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/local_vram.hpp"
#include "src/core/hip/snapshot_transfer.hpp"
#include "src/core/hip/state_memory.hpp"
#include "src/models/flint/hip/flint_attention.hpp"  // K2 int8 switch
#include "src/models/glimmer/hip/glimmer_attention.hpp"
#include "src/models/inkling2/hip/inkling2_kernels.hpp"
#include "src/models/inkling2/inkling2_state.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/detail/kv_q8_store.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/moe/qwen_moe_prefill.hpp"

namespace superroc::hip {
namespace {

// A longer last pass than the experts take would refuse the prompt.
static_assert(QwenExecutionPolicy::LongestPass(
                  QwenExecutionPolicy::kPromptBatch) <= kKatMoeMaxTokens);

// Keep sizing and execution on the same cap. Only Inkling 2 widens it.
std::uint32_t PromptBatchCap(const core::ModelConfig& config,
                             const QwenExecutionPolicy& policy) {
  constexpr auto kWidest = QwenExecutionPolicy::kPromptBatch;
  if (config.inkling2)
    return std::max(kWidest, models::inkling2::Inkling2PrefillChunk());
  return QwenExecutionPolicy::LongestPass(std::clamp(
      policy.prompt_batch, QwenExecutionPolicy::kMinPromptBatch, kWidest));
}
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

// Incremental snapshots and restores that skip rows the arena still holds, on
// unless the variable is "0" (read once). See
// QwenGpuArena::SetIncrementalSnapshots.
bool CacheDeltaEnabled() {
  static const bool enabled = [] {
    const char* flag = std::getenv("SUPERROC_CACHE_DELTA");
    return flag == nullptr || std::strcmp(flag, "0") != 0;
  }();
  return enabled;
}

// SUPERROC_CACHE_SKIP_ROWS_ONLY=1: a held restore still rewrites the window
// layers' rows, clears their unread prefix and recasts the fp16 plane.
bool CacheSkipRowsOnly() {
  static const bool enabled = [] {
    const char* flag = std::getenv("SUPERROC_CACHE_SKIP_ROWS_ONLY");
    return flag != nullptr && std::strcmp(flag, "1") == 0;
  }();
  return enabled;
}

bool CacheRestoreSkipEnabled() {
  static const bool enabled = [] {
    const char* flag = std::getenv("SUPERROC_CACHE_RESTORE_SKIP");
    return flag == nullptr || std::strcmp(flag, "0") != 0;
  }();
  return enabled;
}

// SUPERROC_CACHE_CHECK=1: after every restore that kept the rows the arena
// held, the whole live state is compared with the snapshot (slow; for tests).
bool CacheCheckEnabled() {
  static const bool enabled = [] {
    const char* flag = std::getenv("SUPERROC_CACHE_CHECK");
    return flag != nullptr && std::strcmp(flag, "1") == 0;
  }();
  return enabled;
}

// Flint's WMMA prompt pass (on unless FLINT_WMMA=0) keeps the fp16 KV plane
// in step with the fp32 rows. Read once.
bool FlintPromptPassWritesFp16Plane() {
  static const bool enabled = [] {
    const char* flag = std::getenv("FLINT_WMMA");
    return flag == nullptr || std::strcmp(flag, "0") != 0;
  }();
  return enabled;
}

// A chain longer than this is replaced by a full copy, which bounds the copies
// of a restore and the allocations one snapshot keeps alive.
constexpr std::uint32_t kMaxKvSegmentDepth = 32;

// One kind of attention plane a segment holds: `rows` rows per plane,
// `bytes_per_position` bytes of each row per token position, a K plane then a
// V plane. The live cache keeps `max_context` positions per row.
struct KvPlaneGeometry {
  std::size_t rows{0};
  std::size_t bytes_per_position{0};
};

// The chassis attention planes: f32 head-major (one row per layer and KV
// head) or f16 / int8 token-major (one row per layer).
KvPlaneGeometry ChassisKvGeometry(const core::ModelConfig& config,
                                  const QwenExecutionPolicy& policy) {
  const bool token_major =
      policy.UsesFp16AttentionKv() || policy.UsesInt8AttentionKv();
  const std::size_t element = policy.UsesFp16AttentionKv()   ? 2
                              : policy.UsesInt8AttentionKv() ? 1
                                                             : 4;
  const std::size_t kv_width =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  return {
      .rows = static_cast<std::size_t>(config.FullAttentionLayerCount()) *
              (token_major ? 1U : config.num_key_value_heads),
      .bytes_per_position =
          CheckedMultiply(token_major ? kv_width : config.head_dim, element),
  };
}

/// INKLING2 compact-payload sections after the compact header: the full
/// slots' rows [0, valid) as one K block then one V block (F16 halves,
/// head-major rows), the local slots' last min(valid, window) ring rows per
/// slot in position order as one K block then one V block (F16, position p at
/// row p % window), and the per-slot conv state (F32). The chassis planes and
/// the deltanet stay null for this family, so the chassis sections are empty.
/// Write, size and restore must agree on these offsets exactly.
struct InklingCompactSections {
  std::size_t full_k_offset{0};
  std::size_t full_v_offset{0};
  std::size_t ring_k_offset{0};
  std::size_t ring_v_offset{0};
  std::size_t conv_offset{0};
  std::size_t conv_bytes{0};
  std::size_t total_bytes{0};
};

InklingCompactSections MakeInklingCompactSections(
    std::uint32_t full_slots, std::uint32_t local_slots, std::size_t kv_width,
    std::uint32_t valid_context, std::uint32_t window, std::uint32_t head_dim,
    std::size_t conv_bytes_total) {
  InklingCompactSections sections;
  // The F16 halves of one plane's rows [0, valid), as K then V blocks.
  const std::size_t full_rows_bytes = CheckedMultiply(
      CheckedMultiply(
          CheckedMultiply(static_cast<std::size_t>(full_slots), kv_width),
          static_cast<std::size_t>(valid_context)),
      2 * sizeof(std::uint16_t));
  const std::uint32_t saved_rows =
      std::min(valid_context, std::max(window, 1U));
  // The F16 halves of the local slots' ring rows, as K then V blocks.
  const std::size_t ring_rows_bytes = CheckedMultiply(
      CheckedMultiply(
          CheckedMultiply(static_cast<std::size_t>(local_slots), kv_width),
          static_cast<std::size_t>(saved_rows)),
      2 * sizeof(std::uint16_t));
  // One plane per stride: the K block, then the V block, then the ring's K
  // block, then the ring's V block, then the conv state.
  const std::size_t full_plane_bytes = CheckedMultiply(
      CheckedMultiply(
          CheckedMultiply(static_cast<std::size_t>(full_slots), kv_width),
          static_cast<std::size_t>(valid_context)),
      sizeof(std::uint16_t));
  const std::size_t ring_plane_bytes = CheckedMultiply(
      CheckedMultiply(
          CheckedMultiply(static_cast<std::size_t>(local_slots), kv_width),
          static_cast<std::size_t>(saved_rows)),
      sizeof(std::uint16_t));
  sections.full_k_offset = kCompactSnapshotHeaderBytes;
  sections.full_v_offset = CheckedSum(sections.full_k_offset, full_plane_bytes);
  sections.ring_k_offset = CheckedSum(sections.full_v_offset, full_plane_bytes);
  sections.ring_v_offset = CheckedSum(sections.ring_k_offset, ring_plane_bytes);
  sections.conv_offset = CheckedSum(sections.ring_v_offset, ring_plane_bytes);
  sections.conv_bytes = conv_bytes_total;
  sections.total_bytes = CheckedSum(sections.conv_offset, sections.conv_bytes);
  return sections;
}

// Inkling 2 full slots: one row per full slot and KV head, F16 halves.
KvPlaneGeometry InklingFullGeometry(
    const core::ModelConfig& config,
    const models::inkling2::KvGeometry& geometry) {
  return {.rows = static_cast<std::size_t>(geometry.full_slots) *
                  config.num_key_value_heads,
          .bytes_per_position =
              CheckedMultiply(config.head_dim, sizeof(std::uint16_t))};
}

// Attention layers a window-compact snapshot keeps whole (no window).
std::vector<std::uint32_t> CompactFullLayers(const core::ModelConfig& config) {
  std::vector<std::uint32_t> layers;
  for (std::uint32_t layer = 0; layer < config.FullAttentionLayerCount();
       ++layer)
    if (config.LayerSwaWindow(layer) == 0)
      layers.push_back(layer);
  return layers;
}

// The full layers' rows of a window-compact chain: KV-head rows of f32.
KvPlaneGeometry CompactFullGeometry(const core::ModelConfig& config) {
  return {
      .rows = CompactFullLayers(config).size() *
              static_cast<std::size_t>(config.num_key_value_heads),
      .bytes_per_position = CheckedMultiply(config.head_dim, sizeof(float))};
}

// The int8 scale planes: one fp16 per 32 elements, token-major.
KvPlaneGeometry ChassisScaleGeometry(const core::ModelConfig& config) {
  const std::size_t kv_width =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  if (kv_width % kQwenQ8BlockSize != 0)
    throw std::length_error("Q8 KV plane is not a multiple of 32 elements");
  return {.rows = config.FullAttentionLayerCount(),
          .bytes_per_position =
              kv_width / kQwenQ8BlockSize * sizeof(std::uint16_t)};
}

// Rows [from, to) of `segment` that a snapshot ending at `valid` reads from
// it: walking from the tail, each segment serves its own rows below the
// first row of the segment after it.
struct KvSegmentView {
  const QwenGpuKvSegment* segment{nullptr};
  std::uint32_t from{0};
  std::uint32_t to{0};
};

std::vector<KvSegmentView> KvSegmentViews(const QwenGpuKvSegment* tail,
                                          std::uint32_t valid) {
  std::vector<KvSegmentView> views;
  std::uint32_t limit = valid;
  for (const auto* segment = tail; segment != nullptr && limit != 0;
       segment = segment->previous.get()) {
    const std::uint32_t to = std::min(limit, segment->end);
    if (to > segment->begin)
      views.push_back({segment, segment->begin, to});
    limit = std::min(limit, segment->begin);
  }
  if (limit != 0)
    throw std::logic_error("Qwen snapshot segments do not cover its rows");
  return views;
}

// Byte offset of plane `plane` (0 = K, 1 = V) inside a segment's buffer.
std::size_t SegmentPlaneOffset(const QwenGpuKvSegment& segment,
                               const KvPlaneGeometry& geometry,
                               std::size_t plane) {
  return CheckedMultiply(
      plane, CheckedMultiply(geometry.rows,
                             CheckedMultiply(segment.end - segment.begin,
                                             geometry.bytes_per_position)));
}

// Copies `views` of `buffer` (rows or scales of each segment) into a
// destination laid out as `destination_positions` positions per row, the V
// plane `destination_plane_stride` bytes after the K plane.
void CopyKvSegmentViews(std::span<const KvSegmentView> views, bool scales,
                        const KvPlaneGeometry& geometry,
                        std::uint8_t* destination,
                        std::size_t destination_plane_stride,
                        std::size_t destination_positions, hipStream_t stream,
                        hipMemcpyKind kind) {
  const std::size_t destination_pitch =
      CheckedMultiply(destination_positions, geometry.bytes_per_position);
  for (const auto& view : views) {
    const auto* base = static_cast<const std::uint8_t*>(
        scales ? view.segment->scales : view.segment->rows);
    if (base == nullptr)
      throw std::logic_error("Qwen snapshot segment has no storage");
    const std::size_t source_pitch = CheckedMultiply(
        view.segment->end - view.segment->begin, geometry.bytes_per_position);
    const std::size_t skip = CheckedMultiply(view.from - view.segment->begin,
                                             geometry.bytes_per_position);
    const std::size_t width =
        CheckedMultiply(view.to - view.from, geometry.bytes_per_position);
    for (std::size_t plane = 0; plane < 2; ++plane) {
      const void* segment_plane =
          base + SegmentPlaneOffset(*view.segment, geometry, plane) + skip;
      void* plane_destination =
          destination + plane * destination_plane_stride +
          CheckedMultiply(view.from, geometry.bytes_per_position);
      const hipError_t status =
          hipMemcpy2DAsync(plane_destination, destination_pitch, segment_plane,
                           source_pitch, width, geometry.rows, kind, stream);
      ThrowOnHipError(status, "failed to copy a Qwen snapshot segment");
    }
  }
}

// Copies live rows [segment.begin, segment.end) of both planes into the
// segment's buffer.
void CopyLiveRowsToSegment(SnapshotTransfer& transfer,
                           const KvPlaneGeometry& geometry,
                           const std::uint8_t* live,
                           std::size_t live_plane_stride,
                           std::uint32_t max_context, void* buffer,
                           const QwenGpuKvSegment& segment) {
  if (segment.end == segment.begin)
    return;
  const std::size_t live_pitch =
      CheckedMultiply(max_context, geometry.bytes_per_position);
  const std::size_t target_pitch =
      CheckedMultiply(segment.end - segment.begin, geometry.bytes_per_position);
  for (std::size_t plane = 0; plane < 2; ++plane)
    transfer.Copy2D(
        static_cast<std::uint8_t*>(buffer) +
            SegmentPlaneOffset(segment, geometry, plane),
        target_pitch,
        live + plane * live_plane_stride +
            CheckedMultiply(segment.begin, geometry.bytes_per_position),
        live_pitch, target_pitch, geometry.rows, hipMemcpyDeviceToDevice);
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

// GLIMMER compact ring geometry: per attention layer start position, kept
// rows (trailing window or full prefix) and ring width (rows per layer).
struct GlimmerRingLayout {
  std::vector<std::uint32_t> starts;
  std::vector<std::uint32_t> kept;
  std::vector<std::uint32_t> rows;
  std::size_t plane_elements{0};
};

GlimmerRingLayout MakeGlimmerRingLayout(const core::ModelConfig& config,
                                        std::uint32_t max_context,
                                        std::uint32_t valid_context,
                                        std::uint32_t attention_layers) {
  if (!config.UsesCompactKvLayout()) {
    throw std::logic_error("Glimmer ring layout needs a compact KV config");
  }
  GlimmerRingLayout layout;
  layout.starts.reserve(attention_layers);
  layout.kept.reserve(attention_layers);
  layout.rows.reserve(attention_layers);
  const std::size_t kv_width =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  for (std::uint32_t layer = 0; layer < attention_layers; ++layer) {
    const std::uint32_t rows = config.LayerKvRows(layer, max_context);
    if (rows == 0) {
      throw std::logic_error("Glimmer ring layer has zero rows");
    }
    const std::uint32_t kept = std::min(valid_context, rows);
    layout.starts.push_back(valid_context - kept);
    layout.kept.push_back(kept);
    layout.rows.push_back(rows);
    layout.plane_elements =
        CheckedSum(layout.plane_elements,
                   CheckedMultiply(static_cast<std::size_t>(kept), kv_width));
  }
  return layout;
}

// Preserve live layer offsets. Only the selected layers occupy packed space.
GlimmerRingLayout GlimmerPart(GlimmerRingLayout part, std::uint32_t capacity,
                              std::size_t width, bool full,
                              std::uint32_t begin = 0, std::uint32_t end = 0) {
  part.plane_elements = 0;
  for (std::size_t i = 0; i < part.rows.size(); ++i) {
    if ((part.rows[i] == capacity) != full) {
      part.kept[i] = 0;
    } else if (full) {
      part.starts[i] = begin;
      part.kept[i] = end - begin;
    }
    part.plane_elements =
        CheckedSum(part.plane_elements, CheckedMultiply(part.kept[i], width));
  }
  return part;
}

constexpr std::uint32_t kGlimmerCompactVersion = 3;
constexpr std::size_t kGlimmerCompactLayerMetaBytes = 12;

struct GlimmerCompactLayout {
  std::uint32_t attention_layers{0};
  std::uint32_t kv_width{0};
  std::uint32_t max_context{0};
  std::uint32_t valid_context{0};
  QwenKvCacheStorage kv_storage{QwenKvCacheStorage::kFp32};
  QwenRecurrentStateStorage recurrent_state_storage{
      QwenRecurrentStateStorage::kFp32};
  std::size_t plane_elements{0};
  std::size_t plane_bytes{0};
  std::size_t k_offset{kCompactSnapshotHeaderBytes};
  std::size_t v_offset{0};
  std::size_t metadata_offset{0};
  std::size_t images_offset{0};
  std::size_t total_bytes{0};
  std::vector<std::uint32_t> starts;
  std::vector<std::uint32_t> kept;
  std::vector<std::uint32_t> rows;
  models::qwen::vision::RopeLayout rope;
};

std::size_t GlimmerCompactTotalBytes(std::size_t plane_elements,
                                     std::uint32_t attention_layers,
                                     std::size_t image_count) {
  const std::size_t plane_bytes =
      CheckedMultiply(plane_elements, sizeof(float));
  return CheckedSum(
      kCompactSnapshotHeaderBytes,
      CheckedSum(CheckedMultiply(plane_bytes, 2),
                 CheckedSum(CheckedMultiply(attention_layers,
                                            kGlimmerCompactLayerMetaBytes),
                            CheckedMultiply(image_count, 12))));
}

GlimmerCompactLayout ParseGlimmerCompactLayout(
    std::span<const std::uint8_t> payload) {
  if (payload.size() < kCompactSnapshotHeaderBytes ||
      !std::equal(kCompactSnapshotMagic.begin(), kCompactSnapshotMagic.end(),
                  payload.begin())) {
    throw std::invalid_argument("Glimmer compact snapshot header is invalid");
  }
  if (GetLittleEndian<std::uint32_t>(payload, 8) != kGlimmerCompactVersion ||
      GetLittleEndian<std::uint32_t>(payload, 12) !=
          kCompactSnapshotHeaderBytes ||
      GetLittleEndian<std::uint32_t>(payload, 76) != 0) {
    throw std::invalid_argument("Glimmer compact snapshot version is invalid");
  }
  GlimmerCompactLayout layout;
  layout.attention_layers = GetLittleEndian<std::uint32_t>(payload, 16);
  layout.kv_width = GetLittleEndian<std::uint32_t>(payload, 20);
  layout.max_context = GetLittleEndian<std::uint32_t>(payload, 24);
  layout.valid_context = GetLittleEndian<std::uint32_t>(payload, 28);
  const auto image_count = GetLittleEndian<std::uint32_t>(payload, 72);
  const auto kv_storage_value = GetLittleEndian<std::uint32_t>(payload, 32);
  const auto recurrent_storage_value =
      GetLittleEndian<std::uint32_t>(payload, 36);
  if (layout.attention_layers == 0 || layout.kv_width == 0 ||
      layout.max_context == 0 || layout.valid_context > layout.max_context ||
      image_count > layout.valid_context ||
      kv_storage_value !=
          static_cast<std::uint32_t>(QwenKvCacheStorage::kFp32) ||
      recurrent_storage_value >
          static_cast<std::uint32_t>(QwenRecurrentStateStorage::kBf16) ||
      GetLittleEndian<std::uint64_t>(payload, 48) != 0 ||
      GetLittleEndian<std::uint64_t>(payload, 56) != 0) {
    throw std::invalid_argument("Glimmer compact snapshot metadata is invalid");
  }
  layout.kv_storage = static_cast<QwenKvCacheStorage>(kv_storage_value);
  layout.recurrent_state_storage =
      static_cast<QwenRecurrentStateStorage>(recurrent_storage_value);
  layout.plane_elements =
      SizeFromU64(GetLittleEndian<std::uint64_t>(payload, 40));
  layout.plane_bytes = CheckedMultiply(layout.plane_elements, sizeof(float));
  layout.k_offset = kCompactSnapshotHeaderBytes;
  layout.v_offset = CheckedSum(layout.k_offset, layout.plane_bytes);
  layout.metadata_offset = CheckedSum(layout.v_offset, layout.plane_bytes);
  layout.images_offset = CheckedSum(
      layout.metadata_offset,
      CheckedMultiply(layout.attention_layers, kGlimmerCompactLayerMetaBytes));
  layout.total_bytes =
      CheckedSum(layout.images_offset, CheckedMultiply(image_count, 12));
  if (layout.total_bytes !=
          SizeFromU64(GetLittleEndian<std::uint64_t>(payload, 64)) ||
      layout.total_bytes != payload.size()) {
    throw std::invalid_argument("Glimmer compact snapshot size is invalid");
  }
  layout.starts.reserve(layout.attention_layers);
  layout.kept.reserve(layout.attention_layers);
  layout.rows.reserve(layout.attention_layers);
  std::size_t plane_elements = 0;
  for (std::uint32_t layer = 0; layer < layout.attention_layers; ++layer) {
    const std::size_t offset =
        layout.metadata_offset +
        static_cast<std::size_t>(layer) * kGlimmerCompactLayerMetaBytes;
    const std::uint32_t start = GetLittleEndian<std::uint32_t>(payload, offset);
    const std::uint32_t kept =
        GetLittleEndian<std::uint32_t>(payload, offset + 4);
    const std::uint32_t rows =
        GetLittleEndian<std::uint32_t>(payload, offset + 8);
    if (rows == 0 || kept > rows || kept > layout.valid_context ||
        start != layout.valid_context - kept) {
      throw std::invalid_argument(
          "Glimmer compact snapshot layer metadata is invalid");
    }
    layout.starts.push_back(start);
    layout.kept.push_back(kept);
    layout.rows.push_back(rows);
    plane_elements = CheckedSum(
        plane_elements,
        CheckedMultiply(static_cast<std::size_t>(kept), layout.kv_width));
  }
  if (plane_elements != layout.plane_elements) {
    throw std::invalid_argument(
        "Glimmer compact snapshot plane size is invalid");
  }
  for (std::size_t i = 0; i < image_count; ++i) {
    const auto offset = layout.images_offset + i * 12;
    layout.rope.images.push_back(
        {GetLittleEndian<std::uint32_t>(payload, offset),
         GetLittleEndian<std::uint32_t>(payload, offset + 4),
         GetLittleEndian<std::uint32_t>(payload, offset + 8)});
  }
  layout.rope.Validate(layout.max_context);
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
  if (version == kGlimmerCompactVersion) {
    auto glimmer = ParseGlimmerCompactLayout(payload);
    CompactSnapshotLayout layout{};
    layout.attention_layers = glimmer.attention_layers;
    layout.kv_width = glimmer.kv_width;
    layout.max_context = glimmer.max_context;
    layout.valid_context = glimmer.valid_context;
    layout.kv_storage = glimmer.kv_storage;
    layout.recurrent_state_storage = glimmer.recurrent_state_storage;
    layout.live_kv_elements_per_plane = glimmer.plane_elements;
    layout.live_kv_bytes_per_plane = glimmer.plane_bytes;
    layout.k_offset = glimmer.k_offset;
    layout.v_offset = glimmer.v_offset;
    layout.conv_offset = glimmer.metadata_offset;
    layout.deltanet_offset = glimmer.metadata_offset;
    layout.rope_offset = glimmer.images_offset;
    layout.total_bytes = glimmer.total_bytes;
    layout.rope = std::move(glimmer.rope);
    return layout;
  }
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

// GLIMMER ring snapshot helpers. The packed buffer holds one K plane then
// one V plane; inside a plane each layer occupies kept_rows * kv_width floats
// in position order, head-major [kvh][kept][head_dim].
void GatherGlimmerRingPacked(const core::ModelConfig& config,
                             const std::vector<std::uint32_t>& starts,
                             const std::vector<std::uint32_t>& kepts,
                             const std::vector<std::uint32_t>& rows_vec,
                             std::size_t plane_elements,
                             const float* d_kv_cache,
                             std::size_t live_plane_elements, void* packed,
                             hipStream_t stream) {
  const std::uint32_t nkv = config.num_key_value_heads;
  const std::uint32_t hd = config.head_dim;
  const std::size_t kv_width = static_cast<std::size_t>(nkv) * hd;
  const std::size_t plane_bytes =
      CheckedMultiply(plane_elements, sizeof(float));
  std::size_t live_base = 0;
  std::size_t packed_base = 0;
  for (std::size_t layer = 0; layer < rows_vec.size(); ++layer) {
    const std::uint32_t rows = rows_vec[layer];
    const std::uint32_t kept = kepts[layer];
    const std::uint32_t start = starts[layer];
    if (kept != 0) {
      const std::uint32_t start_slot = start % rows;
      const std::uint32_t first = std::min(kept, rows - start_slot);
      const std::uint32_t second = kept - first;
      const std::size_t src_pitch =
          CheckedMultiply(static_cast<std::size_t>(rows) * hd, sizeof(float));
      const std::size_t dst_pitch =
          CheckedMultiply(static_cast<std::size_t>(kept) * hd, sizeof(float));
      for (std::size_t half = 0; half < 2; ++half) {
        const float* source =
            d_kv_cache + live_base + half * live_plane_elements;
        auto* dest = static_cast<std::uint8_t*>(packed) + half * plane_bytes +
                     CheckedMultiply(packed_base, sizeof(float));
        ThrowOnHipError(
            hipMemcpy2DAsync(
                dest, dst_pitch,
                source + static_cast<std::size_t>(start_slot) * hd, src_pitch,
                CheckedMultiply(static_cast<std::size_t>(first) * hd,
                                sizeof(float)),
                nkv, hipMemcpyDeviceToDevice, stream),
            "failed to gather Glimmer ring snapshot rows");
        if (second != 0) {
          ThrowOnHipError(
              hipMemcpy2DAsync(
                  dest + CheckedMultiply(static_cast<std::size_t>(first) * hd,
                                         sizeof(float)),
                  dst_pitch, source, src_pitch,
                  CheckedMultiply(static_cast<std::size_t>(second) * hd,
                                  sizeof(float)),
                  nkv, hipMemcpyDeviceToDevice, stream),
              "failed to gather Glimmer ring snapshot rows");
        }
      }
    }
    live_base = CheckedSum(
        live_base, CheckedMultiply(static_cast<std::size_t>(rows), kv_width));
    packed_base = CheckedSum(
        packed_base, CheckedMultiply(static_cast<std::size_t>(kept), kv_width));
  }
}

void ScatterGlimmerRingPacked(const void* packed, hipMemcpyKind kind,
                              const core::ModelConfig& config,
                              const std::vector<std::uint32_t>& starts,
                              const std::vector<std::uint32_t>& kepts,
                              const std::vector<std::uint32_t>& rows_vec,
                              std::size_t plane_elements, float* d_kv_cache,
                              std::size_t live_plane_elements,
                              hipStream_t stream) {
  const std::uint32_t nkv = config.num_key_value_heads;
  const std::uint32_t hd = config.head_dim;
  const std::size_t kv_width = static_cast<std::size_t>(nkv) * hd;
  const std::size_t plane_bytes =
      CheckedMultiply(plane_elements, sizeof(float));
  std::size_t live_base = 0;
  std::size_t packed_base = 0;
  for (std::size_t layer = 0; layer < rows_vec.size(); ++layer) {
    const std::uint32_t rows = rows_vec[layer];
    const std::uint32_t kept = kepts[layer];
    const std::uint32_t start = starts[layer];
    if (kept != 0) {
      const std::uint32_t start_slot = start % rows;
      const std::uint32_t first = std::min(kept, rows - start_slot);
      const std::uint32_t second = kept - first;
      const std::size_t src_pitch =
          CheckedMultiply(static_cast<std::size_t>(kept) * hd, sizeof(float));
      const std::size_t dst_pitch =
          CheckedMultiply(static_cast<std::size_t>(rows) * hd, sizeof(float));
      for (std::size_t half = 0; half < 2; ++half) {
        const auto* source = static_cast<const std::uint8_t*>(packed) +
                             half * plane_bytes +
                             CheckedMultiply(packed_base, sizeof(float));
        float* dest = d_kv_cache + live_base + half * live_plane_elements;
        ThrowOnHipError(
            hipMemcpy2DAsync(
                dest + static_cast<std::size_t>(start_slot) * hd, dst_pitch,
                source, src_pitch,
                CheckedMultiply(static_cast<std::size_t>(first) * hd,
                                sizeof(float)),
                nkv, kind, stream),
            "failed to restore Glimmer ring snapshot rows");
        if (second != 0) {
          ThrowOnHipError(
              hipMemcpy2DAsync(
                  dest, dst_pitch,
                  source + CheckedMultiply(static_cast<std::size_t>(first) * hd,
                                           sizeof(float)),
                  src_pitch,
                  CheckedMultiply(static_cast<std::size_t>(second) * hd,
                                  sizeof(float)),
                  nkv, kind, stream),
              "failed to restore Glimmer ring snapshot rows");
        }
      }
    }
    live_base = CheckedSum(
        live_base, CheckedMultiply(static_cast<std::size_t>(rows), kv_width));
    packed_base = CheckedSum(
        packed_base, CheckedMultiply(static_cast<std::size_t>(kept), kv_width));
  }
}

void RebuildGlimmerAuxPlanes(
    const core::ModelConfig& config, std::uint32_t max_context,
    std::uint32_t valid_context, const std::vector<std::uint32_t>& rows_vec,
    float* d_kv_cache, void* d_f16, void* d_kv8, float* d_kv8_scales,
    std::size_t live_plane_elements, hipStream_t stream) {
  const std::uint32_t nkv = config.num_key_value_heads;
  const std::uint32_t hd = config.head_dim;
  const std::size_t kv_width = static_cast<std::size_t>(nkv) * hd;
  const std::size_t legacy_plane = CheckedMultiply(
      CheckedMultiply(CheckedMultiply(config.FullAttentionLayerCount(), nkv),
                      max_context),
      hd);
  std::size_t live_base = 0;
  for (std::size_t layer = 0; layer < rows_vec.size(); ++layer) {
    const std::uint32_t rows = rows_vec[layer];
    const std::uint32_t valid_rows = std::min(valid_context, rows);
    if (valid_rows != 0 && d_f16 != nullptr) {
      const float* layer_k = d_kv_cache + live_base;
      auto* layer_kf16 = static_cast<std::uint16_t*>(d_f16) + live_base;
      const std::uint32_t ring_rows =
          config.LayerKvRing(static_cast<std::uint32_t>(layer), max_context)
              ? rows
              : 0U;
      const auto cast = LaunchGlimmerCastKvRing(layer_k, layer_kf16, nkv, hd,
                                                rows, live_plane_elements, 0U,
                                                valid_rows, ring_rows, stream);
      if (!cast.ok) {
        throw std::runtime_error(cast.error != nullptr
                                     ? cast.error
                                     : "glimmer snapshot fp16 kv cast failed");
      }
    }
    if (valid_rows != 0 && d_kv8 != nullptr && d_kv8_scales != nullptr &&
        config.LayerSwaWindow(static_cast<std::uint32_t>(layer)) == 0U) {
      const float* layer_k = d_kv_cache + live_base;
      const auto q8 = LaunchFlintKv8QuantLocal(
          layer_k, layer_k + live_plane_elements, d_kv8, d_kv8_scales,
          static_cast<std::uint32_t>(layer), rows, max_context, nkv, hd, 0U,
          valid_rows, legacy_plane, legacy_plane / hd, stream);
      if (!q8.ok) {
        throw std::runtime_error(q8.error != nullptr
                                     ? q8.error
                                     : "glimmer snapshot int8 kv quant failed");
      }
    }
    live_base = CheckedSum(
        live_base, CheckedMultiply(static_cast<std::size_t>(rows), kv_width));
  }
}

}  // namespace

models::qwen::vision::RopeLayout QwenGpuSnapshot::ReadRopeLayout(
    std::span<const std::uint8_t> payload) {
  // An image-less payload has no rope section on either family: an empty
  // layout, which the device input's restore early-returns on. The chassis
  // layout below would refuse such a payload's inkling2 header (its slot
  // fields mean other things), so read the image count first. The payload's
  // integrity still gates at the file checksum and the arena's restore.
  if (payload.size() >= kCompactSnapshotHeaderBytes &&
      GetLittleEndian<std::uint32_t>(payload, 72) == 0) {
    return {};
  }
  return ParseCompactSnapshotLayout(payload).rope;
}

QwenGpuKvSegment::~QwenGpuKvSegment() {
  if (rows != nullptr) {
    (void)core::hip::StateMemory::Shared().Give(rows);
  }
  if (scales != nullptr) {
    (void)core::hip::StateMemory::Shared().Give(scales);
  }
}

QwenGpuSnapshot::~QwenGpuSnapshot() {
  if (d_glimmer_kv_ != nullptr) {
    (void)core::hip::StateMemory::Shared().Give(d_glimmer_kv_);
  }
  if (d_inkling_ring_ != nullptr) {
    (void)core::hip::StateMemory::Shared().Give(d_inkling_ring_);
  }
  if (d_inkling_conv_ != nullptr) {
    (void)core::hip::StateMemory::Shared().Give(d_inkling_conv_);
  }
  if (d_ssm_conv_ != nullptr) {
    (void)core::hip::StateMemory::Shared().Give(d_ssm_conv_);
  }
  if (d_ssm_deltanet_ != nullptr) {
    (void)core::hip::StateMemory::Shared().Give(d_ssm_deltanet_);
  }
}

std::size_t QwenGpuSnapshot::CompactPayloadBytes() const {
  if (resident_)
    throw std::logic_error("cannot compact a resident Qwen snapshot");
  if (is_inkling_) {
    // The loop's compact payload: the full slots' rows [0, valid) as K then V
    // blocks (F16), the local slots' ring rows as K then V blocks, and the
    // per-slot conv state (F32). The chassis planes and the deltanet stay
    // null for this family, so the chassis sections below are empty.
    return MakeInklingCompactSections(inkling_full_slots_, inkling_local_slots_,
                                      kv_width_, valid_context_,
                                      inkling_window_, inkling_head_dim_,
                                      inkling_conv_bytes_)
        .total_bytes;
  }
  if (glimmer_ring_) {
    if (glimmer_starts_.size() != attention_layers_ ||
        glimmer_kept_.size() != attention_layers_ ||
        glimmer_rows_.size() != attention_layers_) {
      throw std::logic_error("Glimmer compact snapshot metadata is invalid");
    }
    return GlimmerCompactTotalBytes(glimmer_plane_elements_, attention_layers_,
                                    vision_layout_.images.size());
  }
  // When the device snapshot is window-compacted, the host compact
  // layout still describes the FULL layout, so report that full size:
  // SerializeCompact writes the kept windows into the same full layout
  // (zero-filling the dropped rows), so pricing and serialization agree.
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

std::vector<std::pair<std::size_t, std::size_t>>
QwenGpuSnapshot::CompactGrowingRows() const {
  if (resident_)
    throw std::logic_error("cannot compact a resident Qwen snapshot");
  // Both layouts begin with the K plane and then the V plane, each with
  // `valid_context_` positions per layer and head. Glimmer mixes its windows
  // into them; layers with a window have none that grow, which costs nothing.
  const std::size_t position_bytes =
      is_inkling_ ? inkling_head_dim_ * sizeof(std::uint16_t)
                  : kv_position_bytes_;
  std::vector<std::pair<std::size_t, std::size_t>> out;
  if (glimmer_ring_ || position_bytes == 0)
    return out;
  const std::size_t element_bytes =
      is_inkling_ || kv_storage_ == QwenKvCacheStorage::kFp16
          ? sizeof(std::uint16_t)
      : kv_storage_ == QwenKvCacheStorage::kInt8 ? sizeof(std::int8_t)
                                                 : sizeof(float);
  const std::size_t rows =
      CheckedMultiply(is_inkling_ ? inkling_full_slots_ : attention_layers_,
                      CheckedMultiply(kv_width_, element_bytes)) /
      position_bytes;
  const std::size_t bytes = CheckedMultiply(valid_context_, position_bytes);
  for (std::size_t row = 0; row < 2 * rows; ++row)
    out.emplace_back(kCompactSnapshotHeaderBytes + CheckedMultiply(row, bytes),
                     bytes);
  return out;
}

std::size_t QwenGpuSnapshot::SerializeCompact(
    std::span<std::uint8_t> destination) const {
  if (resident_)
    throw std::logic_error("cannot compact a resident Qwen snapshot");
  if (is_inkling_) {
    const auto sections = MakeInklingCompactSections(
        inkling_full_slots_, inkling_local_slots_, kv_width_, valid_context_,
        inkling_window_, inkling_head_dim_, inkling_conv_bytes_);
    if (destination.size() != sections.total_bytes) {
      throw std::invalid_argument(
          "inkling2 compact snapshot destination size is invalid");
    }
    // Header: the chassis fields stay zero (the chassis planes and the
    // deltanet are null); the loop's own fields ride in their place: the slot
    // counts, the F16 row width, the storages (the planes are F16, the conv
    // state is F32) and the total. Reserved fields stay zero.
    std::fill_n(destination.begin(), kCompactSnapshotHeaderBytes,
                std::uint8_t{0});
    std::copy(kCompactSnapshotMagic.begin(), kCompactSnapshotMagic.end(),
              destination.begin());
    PutLittleEndian<std::uint32_t>(destination, 8, kCompactSnapshotVersion);
    PutLittleEndian<std::uint32_t>(
        destination, 12,
        static_cast<std::uint32_t>(kCompactSnapshotHeaderBytes));
    PutLittleEndian<std::uint32_t>(destination, 16, inkling_full_slots_);
    PutLittleEndian<std::uint32_t>(destination, 20, kv_width_);
    PutLittleEndian<std::uint32_t>(destination, 24, max_context_);
    PutLittleEndian<std::uint32_t>(destination, 28, valid_context_);
    PutLittleEndian<std::uint32_t>(
        destination, 32, static_cast<std::uint32_t>(QwenKvCacheStorage::kFp16));
    PutLittleEndian<std::uint32_t>(
        destination, 36,
        static_cast<std::uint32_t>(QwenRecurrentStateStorage::kFp32));
    PutLittleEndian<std::uint32_t>(destination, 40, inkling_local_slots_);
    PutLittleEndian<std::uint32_t>(destination, 48, inkling_head_dim_);
    PutLittleEndian<std::uint64_t>(
        destination, 64, static_cast<std::uint64_t>(sections.total_bytes));
    // One private stream covers every copy of this serialization; the
    // synchronize below waits for all of them.
    hipStream_t copy_stream = nullptr;
    ThrowOnHipError(
        hipStreamCreateWithFlags(&copy_stream, hipStreamNonBlocking),
        "failed to create an inkling2 snapshot stream");
    struct StreamGuard {
      hipStream_t stream;
      ~StreamGuard() { (void)hipStreamDestroy(stream); }
    } guard{copy_stream};
    // The full slots' rows [0, valid): each segment's own rows (a boundary
    // capture shares them with the lineage; the views walk the chain), K
    // plane then V plane.
    if (sections.full_v_offset != sections.full_k_offset) {
      const auto views = KvSegmentViews(kv_.get(), valid_context_);
      CopyKvSegmentViews(views, false,
                         {.rows = CheckedMultiply(
                              static_cast<std::size_t>(inkling_full_slots_),
                              kv_width_ / inkling_head_dim_),
                          .bytes_per_position = CheckedMultiply(
                              inkling_head_dim_, sizeof(std::uint16_t))},
                         destination.data() + sections.full_k_offset,
                         sections.full_v_offset - sections.full_k_offset,
                         valid_context_, copy_stream, hipMemcpyDeviceToHost);
    }
    SnapshotTransfer transfer;
    // The local slots' ring rows: the last min(valid, window) rows per
    // (slot, head), K plane then V plane, position p at row p % window.
    const std::size_t ring_rows_bytes =
        sections.ring_v_offset - sections.ring_k_offset;
    if (ring_rows_bytes != 0) {
      if (d_inkling_ring_ == nullptr) {
        throw std::logic_error("inkling2 compact snapshot has no ring");
      }
      const std::uint32_t saved_rows =
          std::min(valid_context_, std::max(inkling_window_, 1U));
      const std::size_t row_bytes = CheckedMultiply(
          static_cast<std::size_t>(inkling_head_dim_), sizeof(std::uint16_t));
      const std::size_t compact_pitch = CheckedMultiply(saved_rows, row_bytes);
      // The ring rows are the (slot, head) pairs: slots x KV heads.
      const std::size_t slot_head_rows =
          CheckedMultiply(static_cast<std::size_t>(inkling_local_slots_),
                          kv_width_ / inkling_head_dim_);
      const std::size_t compact_plane_bytes = CheckedMultiply(
          CheckedMultiply(slot_head_rows, saved_rows), row_bytes);
      for (std::size_t plane = 0; plane < 2; ++plane) {
        // The snapshot's compact ring: rows [0, saved) per (slot, head) in
        // position order (the capture gathered them there, wrap split
        // included), K plane then V plane, compact_pitch apart. One run per
        // plane moves all slots and heads; the payload keeps the same
        // position order, which the restore scatters back by position.
        const auto* plane_source =
            static_cast<const std::uint8_t*>(
                static_cast<const void*>(d_inkling_ring_)) +
            plane * compact_plane_bytes;
        std::uint8_t* plane_dest =
            destination.data() + sections.ring_k_offset +
            plane * (sections.ring_v_offset - sections.ring_k_offset);
        transfer.Copy2D(plane_dest, compact_pitch, plane_source, compact_pitch,
                        compact_pitch, slot_head_rows, hipMemcpyDeviceToHost);
      }
    }
    if (sections.conv_bytes != 0) {
      if (d_inkling_conv_ == nullptr) {
        throw std::logic_error("inkling2 compact snapshot has no conv state");
      }
      transfer.Copy(destination.data() + sections.conv_offset, d_inkling_conv_,
                    sections.conv_bytes, hipMemcpyDeviceToHost);
    }
    ThrowOnHipError(hipStreamSynchronize(copy_stream),
                    "failed to copy the inkling2 compact snapshot");
    return destination.size();
  }
  if (glimmer_ring_) {
    if (glimmer_starts_.size() != attention_layers_ ||
        glimmer_kept_.size() != attention_layers_ ||
        glimmer_rows_.size() != attention_layers_) {
      throw std::logic_error("Glimmer compact snapshot metadata is invalid");
    }
    const std::size_t plane_bytes =
        CheckedMultiply(glimmer_plane_elements_, sizeof(float));
    const std::size_t expected =
        GlimmerCompactTotalBytes(glimmer_plane_elements_, attention_layers_,
                                 vision_layout_.images.size());
    if (destination.size() != expected ||
        payload_bytes_ != CheckedMultiply(plane_bytes, 2)) {
      throw std::invalid_argument(
          "Glimmer compact snapshot destination size is invalid");
    }
    std::fill_n(destination.begin(), kCompactSnapshotHeaderBytes,
                std::uint8_t{0});
    std::copy(kCompactSnapshotMagic.begin(), kCompactSnapshotMagic.end(),
              destination.begin());
    PutLittleEndian<std::uint32_t>(destination, 8, kGlimmerCompactVersion);
    PutLittleEndian<std::uint32_t>(
        destination, 12,
        static_cast<std::uint32_t>(kCompactSnapshotHeaderBytes));
    PutLittleEndian<std::uint32_t>(destination, 16, attention_layers_);
    PutLittleEndian<std::uint32_t>(destination, 20, kv_width_);
    PutLittleEndian<std::uint32_t>(destination, 24, max_context_);
    PutLittleEndian<std::uint32_t>(destination, 28, valid_context_);
    PutLittleEndian<std::uint32_t>(destination, 32,
                                   static_cast<std::uint32_t>(kv_storage_));
    PutLittleEndian<std::uint32_t>(
        destination, 36, static_cast<std::uint32_t>(recurrent_state_storage_));
    PutLittleEndian<std::uint64_t>(
        destination, 40, static_cast<std::uint64_t>(glimmer_plane_elements_));
    PutLittleEndian<std::uint64_t>(destination, 64,
                                   static_cast<std::uint64_t>(expected));
    PutLittleEndian<std::uint32_t>(destination, 72,
                                   vision_layout_.images.size());
    if (plane_bytes && kv_) {
      // Interleave full segments and retained windows in the original v3 order.
      const auto views = KvSegmentViews(kv_.get(), valid_context_);
      const auto row = kv_position_bytes_;
      const auto width = CheckedMultiply(kv_width_, sizeof(float));
      const auto heads = width / row;
      const auto layers =
          std::count(glimmer_rows_.begin(), glimmer_rows_.end(), max_context_);
      const auto local_plane = plane_bytes - layers * width * valid_context_;
      SnapshotTransfer transfer;
      for (std::size_t half = 0; half < 2; ++half) {
        auto* dst = destination.data() + kCompactSnapshotHeaderBytes +
                    half * plane_bytes;
        std::size_t slot = half * layers;
        std::size_t local = half * local_plane;
        for (std::size_t i = 0; i < attention_layers_; ++i) {
          const auto bytes = width * glimmer_kept_[i];
          if (glimmer_rows_[i] == max_context_) {
            for (const auto& v : views) {
              const auto pitch = (v.to - v.from) * row;
              const auto* src =
                  static_cast<const std::uint8_t*>(v.segment->rows);
              transfer.Copy2D(dst + v.from * row, valid_context_ * row,
                              src + slot * heads * pitch, pitch, pitch, heads);
            }
            ++slot;
          } else {
            transfer.Copy(
                dst, static_cast<const std::uint8_t*>(d_glimmer_kv_) + local,
                bytes, hipMemcpyDeviceToHost);
            local += bytes;
          }
          dst += bytes;
        }
      }
    } else if (plane_bytes != 0) {
      if (d_glimmer_kv_ == nullptr) {
        throw std::logic_error("Glimmer compact snapshot has no KV storage");
      }
      SnapshotTransfer transfer;
      transfer.Copy(destination.data() + kCompactSnapshotHeaderBytes,
                    d_glimmer_kv_, CheckedMultiply(plane_bytes, 2),
                    hipMemcpyDeviceToHost);
    }
    const std::size_t metadata_offset = CheckedSum(
        kCompactSnapshotHeaderBytes, CheckedMultiply(plane_bytes, 2));
    for (std::uint32_t layer = 0; layer < attention_layers_; ++layer) {
      const std::size_t offset =
          metadata_offset +
          static_cast<std::size_t>(layer) * kGlimmerCompactLayerMetaBytes;
      PutLittleEndian<std::uint32_t>(destination, offset,
                                     glimmer_starts_[layer]);
      PutLittleEndian<std::uint32_t>(destination, offset + 4,
                                     glimmer_kept_[layer]);
      PutLittleEndian<std::uint32_t>(destination, offset + 8,
                                     glimmer_rows_[layer]);
    }
    vision_layout_.Validate(max_context_);
    const std::size_t images_offset = CheckedSum(
        metadata_offset,
        CheckedMultiply(attention_layers_, kGlimmerCompactLayerMetaBytes));
    for (std::size_t i = 0; i < vision_layout_.images.size(); ++i) {
      const auto& grid = vision_layout_.images[i];
      const auto offset = images_offset + i * 12;
      PutLittleEndian<std::uint32_t>(destination, offset, grid.offset);
      PutLittleEndian<std::uint32_t>(destination, offset + 4, grid.height);
      PutLittleEndian<std::uint32_t>(destination, offset + 8, grid.width);
    }
    return destination.size();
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
  if (compact_swa_) {
    // A window-compact snapshot serializes into the same full compact
    // layout: each layer's kept rows go to their original positions and the
    // dropped prefix rows are zero-filled, so the payload is deterministic
    // and RestoreCompactSnapshot reads it like any other. The non-chain
    // layout packs every layer's kept block into one segment; the chain
    // layout keeps the full layers' rows in the segment chain and the
    // windows in kv_window_.
    if (swa_windows_.size() != attention_layers_ ||
        swa_plane_offsets_.size() != attention_layers_) {
      throw std::logic_error("Qwen compact snapshot window list is invalid");
    }
    if (layout.live_kv_bytes_per_plane != 0) {
      const std::uint32_t valid = valid_context_;
      const std::size_t bpp = kv_position_bytes_;
      std::vector<std::uint32_t> full_layer_ids;
      for (std::uint32_t layer = 0; layer < attention_layers_; ++layer)
        if (swa_windows_[layer] == 0)
          full_layer_ids.push_back(layer);
      const std::size_t full_layers = full_layer_ids.size();
      const std::size_t layer_rows =
          compact_chain_ ? full_layers : attention_layers_;
      if (layer_rows == 0 || kv_plane_rows_ == 0 ||
          kv_plane_rows_ % layer_rows != 0) {
        throw std::logic_error("Qwen compact snapshot rows are invalid");
      }
      const std::size_t kv_heads = kv_plane_rows_ / layer_rows;
      const std::size_t row_pitch = CheckedMultiply(valid, bpp);
      const std::size_t layer_pitch = CheckedMultiply(kv_heads, row_pitch);
      const auto kept_of = [&](std::size_t layer) {
        const std::uint32_t window = swa_windows_[layer];
        return window == 0 || valid <= window ? valid : window;
      };
      const auto plane_base = [&](std::size_t plane) {
        return destination.data() +
               (plane == 0 ? layout.k_offset : layout.v_offset);
      };
      const auto zero_prefix = [&](std::size_t plane, std::uint32_t layer,
                                   std::uint32_t kept) {
        if (kept >= valid)
          return;
        const std::size_t dropped = CheckedMultiply(valid - kept, bpp);
        auto* base = plane_base(plane) + CheckedMultiply(layer, layer_pitch);
        for (std::size_t row = 0; row < kv_heads; ++row)
          std::memset(base + CheckedMultiply(row, row_pitch), 0, dropped);
      };
      if (!compact_chain_) {
        if (kv_ == nullptr || kv_->rows == nullptr) {
          throw std::logic_error("Qwen compact snapshot has no KV rows");
        }
        const auto* source = static_cast<const std::uint8_t*>(kv_->rows);
        for (std::size_t plane = 0; plane < 2; ++plane)
          for (std::uint32_t layer = 0; layer < attention_layers_; ++layer) {
            const std::uint32_t kept = kept_of(layer);
            const std::size_t copy_bytes = CheckedMultiply(kept, bpp);
            zero_prefix(plane, layer, kept);
            if (copy_bytes != 0)
              transfer.Copy2D(
                  plane_base(plane) + CheckedMultiply(layer, layer_pitch) +
                      CheckedMultiply(valid - kept, bpp),
                  row_pitch,
                  source + plane * swa_plane_bytes_ +
                      static_cast<std::size_t>(swa_plane_offsets_[layer]),
                  copy_bytes, copy_bytes, kv_heads);
          }
      } else {
        if (kv_ == nullptr || kv_window_ == nullptr) {
          throw std::logic_error("Qwen compact snapshot has no KV rows");
        }
        const KvPlaneGeometry chain{
            .rows = CheckedMultiply(full_layers, kv_heads),
            .bytes_per_position = bpp};
        for (std::size_t plane = 0; plane < 2; ++plane)
          for (const auto& view : KvSegmentViews(kv_.get(), valid)) {
            const std::size_t source_pitch =
                CheckedMultiply(static_cast<std::size_t>(view.segment->end -
                                                         view.segment->begin),
                                bpp);
            for (std::size_t k = 0; k < full_layers; ++k) {
              const std::size_t width = CheckedMultiply(
                  static_cast<std::size_t>(view.to - view.from), bpp);
              if (width == 0)
                continue;
              transfer.Copy2D(
                  plane_base(plane) +
                      CheckedMultiply(
                          CheckedMultiply(full_layer_ids[k], kv_heads),
                          row_pitch) +
                      CheckedMultiply(view.from, bpp),
                  row_pitch,
                  static_cast<const std::uint8_t*>(view.segment->rows) +
                      SegmentPlaneOffset(*view.segment, chain, plane) +
                      CheckedMultiply(k,
                                      CheckedMultiply(kv_heads, source_pitch)) +
                      CheckedMultiply(view.from - view.segment->begin, bpp),
                  source_pitch, width, kv_heads);
            }
          }
        std::size_t window_plane_bytes = 0;
        for (std::uint32_t layer = 0; layer < attention_layers_; ++layer)
          if (swa_windows_[layer] != 0)
            window_plane_bytes =
                CheckedSum(window_plane_bytes,
                           CheckedMultiply(kept_of(layer),
                                           CheckedMultiply(kv_heads, bpp)));
        const auto* windows =
            static_cast<const std::uint8_t*>(kv_window_->rows);
        if (windows == nullptr && window_plane_bytes != 0) {
          throw std::logic_error("Qwen compact snapshot has no KV windows");
        }
        std::size_t offset = 0;
        for (std::uint32_t layer = 0; layer < attention_layers_; ++layer) {
          if (swa_windows_[layer] == 0)
            continue;
          const std::uint32_t kept = kept_of(layer);
          const std::size_t copy_bytes = CheckedMultiply(kept, bpp);
          for (std::size_t plane = 0; plane < 2; ++plane) {
            zero_prefix(plane, layer, kept);
            if (copy_bytes != 0)
              transfer.Copy2D(
                  plane_base(plane) + CheckedMultiply(layer, layer_pitch) +
                      CheckedMultiply(valid - kept, bpp),
                  row_pitch, windows + plane * window_plane_bytes + offset,
                  copy_bytes, copy_bytes, kv_heads);
          }
          offset += CheckedMultiply(kv_heads, copy_bytes);
        }
      }
    }
  } else if (layout.live_kv_bytes_per_plane != 0 &&
             (kv_ == nullptr || kv_->previous != nullptr || kv_->begin != 0)) {
    // Incremental snapshot: each segment's rows go to their positions in
    // the same flat layout a full snapshot writes.
    if (kv_ == nullptr || kv_plane_rows_ == 0 ||
        CheckedMultiply(kv_plane_rows_,
                        CheckedMultiply(valid_context_, kv_position_bytes_)) !=
            layout.live_kv_bytes_per_plane ||
        layout.v_offset < layout.k_offset) {
      throw std::logic_error("Qwen compact snapshot segments are invalid");
    }
    const auto views = KvSegmentViews(kv_.get(), valid_context_);
    hipStream_t copy_stream = nullptr;
    ThrowOnHipError(
        hipStreamCreateWithFlags(&copy_stream, hipStreamNonBlocking),
        "failed to create a Qwen snapshot stream");
    struct StreamGuard {
      hipStream_t stream;
      ~StreamGuard() { (void)hipStreamDestroy(stream); }
    } guard{copy_stream};
    CopyKvSegmentViews(
        views, false,
        {.rows = kv_plane_rows_, .bytes_per_position = kv_position_bytes_},
        destination.data() + layout.k_offset, layout.v_offset - layout.k_offset,
        valid_context_, copy_stream, hipMemcpyDeviceToHost);
    if (kv_storage_ == QwenKvCacheStorage::kInt8) {
      if (layout.v_scale_offset < layout.k_scale_offset)
        throw std::logic_error("Qwen compact snapshot scales are invalid");
      CopyKvSegmentViews(views, true,
                         {.rows = attention_layers_,
                          .bytes_per_position = kv_width_ / kQwenQ8BlockSize *
                                                sizeof(std::uint16_t)},
                         destination.data() + layout.k_scale_offset,
                         layout.v_scale_offset - layout.k_scale_offset,
                         valid_context_, copy_stream, hipMemcpyDeviceToHost);
    }
    ThrowOnHipError(hipStreamSynchronize(copy_stream),
                    "failed to copy Qwen snapshot segments");
  } else if (layout.live_kv_bytes_per_plane != 0) {
    const std::size_t kv_element_bytes =
        kv_storage_ == QwenKvCacheStorage::kFp16   ? sizeof(std::uint16_t)
        : kv_storage_ == QwenKvCacheStorage::kInt8 ? sizeof(std::int8_t)
                                                   : sizeof(float);
    const std::size_t source_pitch = CheckedMultiply(
        CheckedMultiply(valid_context_, kv_width_), kv_element_bytes);
    const void* source = kv_->rows;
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
      if (kv_->scales == nullptr) {
        throw std::logic_error("Qwen compact snapshot has no KV scale plane");
      }
      const std::size_t scale_width = kv_width_ / kQwenQ8BlockSize;
      const std::size_t scale_pitch =
          CheckedMultiply(valid_context_, scale_width * sizeof(std::uint16_t));
      const std::size_t full_scale_plane_bytes = CheckedMultiply(
          kv_elements_per_plane_ / kQwenQ8BlockSize, sizeof(std::uint16_t));
      transfer.Copy2D(destination.data() + layout.k_scale_offset,
                      layout.live_kv_scale_bytes_per_plane / attention_layers_,
                      kv_->scales, scale_pitch,
                      layout.live_kv_scale_bytes_per_plane / attention_layers_,
                      attention_layers_);
      transfer.Copy2D(destination.data() + layout.v_scale_offset,
                      layout.live_kv_scale_bytes_per_plane / attention_layers_,
                      static_cast<const std::uint8_t*>(kv_->scales) +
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
  const std::size_t batch =
      std::min<std::size_t>(context, PromptBatchCap(config, policy));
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
  if (config.flint) {
    // Flint mirrored-ring slot words, staged beside the positions.
    AddAllocation(std::max<std::size_t>(batch, 2), sizeof(std::uint32_t),
                  &scratch);
  }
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
  // Half-precision rows of a dense check; null keeps the short check.
  CheckedAdd(VerifyHalfBytes(config), &scratch);

  // Expert buffers: the arena's, then the executor's for K-quant experts. The
  // config does not say which type the experts have, so both count.
  if (config.is_moe) {
    const std::size_t used = config.expert_used_count;
    const std::size_t ff = config.expert_feed_forward_length;
    const std::size_t shared_ff = config.expert_shared_feed_forward_length;
    AddAllocation(CheckedMultiply(batch, config.expert_count), sizeof(float),
                  &scratch);
    AddAllocation(CheckedMultiply(CheckedMultiply(batch, used), 2),
                  sizeof(float), &scratch);
    AddAllocation(CheckedMultiply(batch, 2), sizeof(float), &scratch);
    AddAllocation(CheckedMultiply(CheckedMultiply(batch, hidden), 2),
                  sizeof(float), &scratch);
    const std::size_t slots = CheckedMultiply(kMoeSlotRows, used);
    AddAllocation(CheckedMultiply(slots, hidden), sizeof(float), &scratch);
    AddAllocation(CheckedMultiply(CheckedMultiply(slots, ff), 2), sizeof(float),
                  &scratch);
    AddAllocation(CheckedMultiply(kMoeSlotRows, shared_ff), sizeof(float),
                  &scratch);
    AddAllocation(CheckedMultiply(CheckedMultiply(batch, shared_ff), 2),
                  sizeof(float), &scratch);
  }

  auto& state = usage.request_state_bytes;
  std::size_t total_kv = 0;
  if (config.inkling2) {
    // The loop keeps its own caches: whole rows for the full slots only.
    const auto tokens = static_cast<std::uint32_t>(context);
    const auto cache = models::inkling2::KvGeometryFor(
        config, tokens, std::max(config.swa_window, 1U));
    AddAllocation(models::inkling2::KvElements(cache), sizeof(std::uint16_t),
                  &state);
    if (models::inkling2::Inkling2Kv8FullEnabled()) {
      CheckedAdd(CheckedMultiply(cache.full_plane_elements, 2), &state);
      AddAllocation(CheckedMultiply(CheckedMultiply(cache.full_slots,
                                                    config.num_key_value_heads),
                                    CheckedMultiply(context, 2)),
                    sizeof(float), &state);
    }
    AddAllocation(
        CheckedMultiply(static_cast<std::size_t>(config.LoopSlotCount()),
                        models::inkling2::ConvStateFloats(config)),
        sizeof(float), &state);
    // One row of step scratch, and eight for a check pass.
    AddAllocation(
        CheckedMultiply(models::inkling2::ScratchElements(config, tokens), 9),
        sizeof(float), &scratch);
  } else if (config.UsesCompactKvLayout()) {
    for (std::uint32_t layer = 0; layer < config.num_layers; ++layer) {
      const std::uint32_t rows =
          config.LayerKvRows(layer, static_cast<std::uint32_t>(context));
      total_kv = CheckedSum(total_kv, CheckedMultiply(rows, kv));
    }
    bool any_ring = false;
    for (std::uint32_t layer = 0; layer < config.num_layers; ++layer) {
      if (config.LayerKvRing(layer, static_cast<std::uint32_t>(context))) {
        any_ring = true;
        break;
      }
    }
    if (any_ring) {
      std::uint64_t cap =
          static_cast<std::uint64_t>(config.swa_window) + batch - 1U;
      if (cap > context) {
        cap = context;
      }
      if (cap < 1U) {
        cap = 1U;
      }
      const std::size_t stage_plane =
          CheckedMultiply(static_cast<std::size_t>(cap), kv);
      AddAllocation(CheckedMultiply(stage_plane, 2), sizeof(float), &scratch);
      AddAllocation(CheckedMultiply(stage_plane, 2), sizeof(std::uint16_t),
                    &scratch);
    }
  } else {
    total_kv = CheckedMultiply(
        CheckedMultiply(CheckedMultiply(config.FullAttentionLayerCount(), kv),
                        context),
        1);
    if (config.flint && FlintMirroredRingEnabled()) {
      // Mirrored ring: window layers hold 2R rows (R = window + largest
      // prompt chunk, rounded up) when 2R fits below the context.
      const std::uint32_t batch_u32 = static_cast<std::uint32_t>(batch);
      const std::uint32_t ring = config.MirroredRingRows(
          static_cast<std::uint32_t>(context), batch_u32);
      if (ring != 0U) {
        total_kv = 0;
        for (std::uint32_t layer = 0; layer < config.num_layers; ++layer) {
          const std::uint32_t rows = config.LayerSwaWindow(layer) != 0U
                                         ? 2U * ring
                                         : static_cast<std::uint32_t>(context);
          total_kv = CheckedSum(total_kv, CheckedMultiply(rows, kv));
        }
      }
    }
  }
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

std::uint32_t QwenGpuArena::PromptRows(const core::ModelConfig& config,
                                       std::uint32_t max_context,
                                       const QwenExecutionPolicy& policy) {
  return std::min(max_context, PromptBatchCap(config, policy));
}

std::size_t QwenGpuArena::EstimateLaterBytes(const core::ModelConfig& config,
                                             std::uint32_t max_context,
                                             QwenExecutionPolicy policy,
                                             bool drafts, bool checkpoints) {
  std::size_t bytes = 0;
  std::size_t recurrent = 0;  // convolution and delta state of all layers
  if (config.inkling2) {
    AddAllocation(
        CheckedMultiply(static_cast<std::size_t>(config.LoopSlotCount()),
                        models::inkling2::ConvStateFloats(config)),
        sizeof(float), &recurrent);
    if (drafts) {
      // Checking a draft keeps the convolution state and the logits of each of
      // its rows, and a copy of the state before them.
      CheckedAdd(CheckedMultiply(recurrent, VerificationRows(config) + 1U),
                 &bytes);
      AddAllocation(
          CheckedMultiply(config.vocab_size, VerificationRows(config)),
          sizeof(float), &bytes);
    }
    if (checkpoints) {
      const auto cache = models::inkling2::KvGeometryFor(
          config, max_context, std::max(config.swa_window, 1U));
      AddAllocation(CheckedMultiply(cache.local_plane_elements, 2),
                    sizeof(std::uint16_t), &bytes);
      CheckedAdd(recurrent, &bytes);
    }
    return bytes;
  }
  const std::size_t layers = config.SsmLayerCount();
  AddAllocation(CheckedMultiply(CheckedMultiply(layers, config.SsmQkvSize()),
                                config.ssm_conv_kernel),
                sizeof(float), &recurrent);
  AddAllocation(
      CheckedMultiply(
          CheckedMultiply(layers, config.ssm_time_step_rank),
          CheckedMultiply(config.ssm_state_size, config.SsmValueSize())),
      QwenRecurrentStateElementBytes(policy.recurrent_state_storage),
      &recurrent);
  CheckedAdd(
      CheckedMultiply(recurrent, (drafts ? 1U : 0U) + (checkpoints ? 1U : 0U)),
      &bytes);
  if (config.flint) {
    const std::size_t hidden = config.hidden_size;
    const std::size_t widest = std::max<std::size_t>(
        {hidden, config.AttentionSize(), config.intermediate_size,
         config.expert_shared_feed_forward_length});
    AddAllocation(
        CheckedMultiply(QwenExecutionPolicy::LongestPass(policy.prompt_batch),
                        CheckedSum(widest, hidden)),
        sizeof(std::uint16_t), &bytes);
  }
  if ((config.flint && FlintKv8DecodeEnabled()) ||
      (config.attention_only && GlimmerKv8FullEnabled())) {
    // Ringed window layers hold 2R scale positions, like the values.
    std::size_t rows = 0;
    const std::uint32_t later_batch =
        std::min(max_context, PromptBatchCap(config, policy));
    if (config.flint && FlintMirroredRingEnabled() &&
        config.MirroredRingRows(max_context, later_batch) != 0U) {
      const std::uint32_t ring =
          config.MirroredRingRows(max_context, later_batch);
      for (std::uint32_t layer = 0; layer < config.num_layers; ++layer) {
        const std::uint32_t layer_rows =
            config.LayerSwaWindow(layer) != 0U ? 2U * ring : max_context;
        rows = CheckedSum(
            rows, CheckedMultiply(layer_rows, config.num_key_value_heads));
      }
    } else {
      rows = CheckedMultiply(
          CheckedMultiply(config.FullAttentionLayerCount(), max_context),
          config.num_key_value_heads);
    }
    CheckedAdd(CheckedMultiply(CheckedMultiply(rows, config.head_dim), 2),
               &bytes);
    AddAllocation(CheckedMultiply(rows, 2), sizeof(float), &bytes);
  }
  return bytes;
}

QwenGpuMemoryUsage QwenGpuArena::GetMemoryUsage() const {
  return EstimateMemoryUsage(config_, max_context_, policy_);
}

std::size_t QwenGpuArena::SnapshotPayloadBytes(
    std::uint32_t valid_context) const {
  if (config_.UsesCompactKvLayout()) {
    if (valid_context > max_context_)
      throw std::length_error("Qwen snapshot exceeds the context length");
    const std::size_t kv_width =
        CheckedMultiply(config_.num_key_value_heads, config_.head_dim);
    std::size_t plane_elements = 0;
    for (std::uint32_t layer = 0; layer < config_.num_layers; ++layer) {
      const std::uint32_t rows = config_.LayerKvRows(layer, max_context_);
      const std::uint32_t kept = std::min(valid_context, rows);
      plane_elements =
          CheckedSum(plane_elements,
                     CheckedMultiply(static_cast<std::size_t>(kept), kv_width));
    }
    return CheckedMultiply(CheckedMultiply(plane_elements, 2), sizeof(float));
  }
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
  if (flint_ring_half_ != 0U) {
    // Mirrored ring snapshots always use the window-compact shape (the
    // window rows of a window layer plus the valid rows of full layers),
    // matching what SaveSnapshot stores below.
    const std::size_t kv_width =
        CheckedMultiply(config_.num_key_value_heads, config_.head_dim);
    std::size_t kept_elements = 0;
    for (std::uint32_t layer = 0; layer < config_.FullAttentionLayerCount();
         ++layer) {
      const std::uint32_t kept =
          config_.LayerSwaWindow(layer) != 0U
              ? SwaCompactKept(config_, layer, valid_context)
              : valid_context;
      kept_elements =
          CheckedSum(kept_elements, CheckedMultiply(kept, kv_width));
    }
    std::size_t payload = CheckedMultiply(kept_elements, 2 * sizeof(float));
    const std::size_t conv_elements_per_layer =
        CheckedMultiply(config_.SsmQkvSize(), config_.ssm_conv_kernel);
    CheckedAdd(
        CheckedMultiply(CheckedMultiply(config_.num_layers -
                                            config_.FullAttentionLayerCount(),
                                        conv_elements_per_layer),
                        sizeof(float)),
        &payload);
    const std::size_t deltanet_elements_per_layer = CheckedMultiply(
        CheckedMultiply(config_.ssm_time_step_rank, config_.ssm_state_size),
        config_.SsmValueSize());
    CheckedAdd(
        CheckedMultiply(
            CheckedMultiply(
                config_.num_layers - config_.FullAttentionLayerCount(),
                deltanet_elements_per_layer),
            QwenRecurrentStateElementBytes(policy_.recurrent_state_storage)),
        &payload);
    return payload;
  }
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

std::optional<std::size_t> QwenGpuArena::LightSnapshotPayloadBytes(
    std::uint32_t valid_context) const {
  if (!restore_skip_ || valid_context == 0 || valid_context > max_context_ ||
      config_.UsesCompactKvLayout() || flint_ring_half_ != 0U)
    return std::nullopt;
  if (config_.inkling2) {
    if (!inkling_kv_.full_slots)
      return std::nullopt;
    auto local = inkling_kv_;
    local.full_slots = 0;
    return InklingSnapshotBytes(config_, local, valid_context, inkling_window_);
  }
  if (!config_.FullAttentionLayerCount() ||
      (SnapshotSwaCompactEnabled() && !policy_.UsesFp16AttentionKv() &&
       !policy_.UsesInt8AttentionKv()))
    return std::nullopt;
  return SnapshotPayloadBytes(0);
}

std::shared_ptr<const QwenGpuKvSegment> QwenGpuArena::LineagePrefix(
    std::uint32_t valid_context, std::uint32_t* begin) const {
  *begin = 0;
  if (!incremental_snapshots_)
    return nullptr;
  auto base = kv_lineage_.lock();
  const std::uint32_t rows = std::min(kv_lineage_rows_, valid_context);
  if (base == nullptr || rows == 0 || base->depth >= kMaxKvSegmentDepth)
    return nullptr;
  // A segment that ends past the first row to copy holds rows the new
  // snapshot never reads (a clip rewrote them, or the snapshot is earlier
  // than the lineage). Chaining on it would keep those rows alive with no
  // charge, so chain on the segment before it and copy from that one's end.
  while (base != nullptr && base->end > rows)
    base = base->Before();
  if (base)
    *begin = base->end;
  return base;
}

std::shared_ptr<const QwenGpuKvSegment> QwenGpuArena::SnapshotBase(
    std::uint32_t valid_context, std::uint32_t* begin) const {
  auto base = LineagePrefix(valid_context, begin);
  // A portable copy needs a chain that owns every row it shares.
  while (base && base->resident)
    base = base->Before();
  *begin = base ? base->end : 0;
  return base;
}

bool QwenGpuArena::HoldsSnapshotRows(
    const QwenGpuSnapshot& snapshot) const noexcept {
  // Full-plane lineage says nothing about overwritten Glimmer ring slots, and
  // nothing about overwritten Flint mirror-ring window slots either: the
  // window rows must always be copied on restore.
  if (snapshot.glimmer_ring_ || flint_ring_half_ != 0U ||
      snapshot.kv_ == nullptr ||
      (snapshot.compact_swa_ && !snapshot.compact_chain_))
    return false;
  const std::lock_guard lock(lineage_mutex_);
  std::uint32_t limit = kv_lineage_rows_;
  for (auto segment = kv_lineage_.lock(); segment;
       segment = segment->Before()) {
    if (segment == snapshot.kv_)
      return limit >= snapshot.valid_context_;
    limit = std::min(limit, segment->begin);
  }
  return false;
}

void QwenGpuArena::MirrorFlintRingPiece(std::uint8_t* destination,
                                        std::size_t plane, std::uint32_t layer,
                                        std::size_t dst_row, std::uint32_t kept,
                                        std::size_t bpp, hipStream_t stream) {
  const std::uint32_t ring = flint_ring_half_;
  if (ring == 0U || kept == 0U) {
    return;
  }
  const std::size_t kv_heads = config_.num_key_value_heads;
  const std::size_t layer_pitch = CheckedMultiply(2U * ring, bpp);
  const std::size_t ring_plane =
      CheckedMultiply(GetAttentionKvPlaneElements(), sizeof(float));
  auto* layer_base = destination + plane * ring_plane +
                     CheckedMultiply(LayerKvBase(layer), sizeof(float));
  const std::size_t a = dst_row;
  const std::size_t b = dst_row + kept;
  // The mirror of [a, b): rows below R map to +R, rows at/above R to -R.
  const std::size_t first_end = std::min(b, static_cast<std::size_t>(ring));
  if (first_end > a) {
    ThrowOnHipError(hipMemcpy2DAsync(layer_base + (a + ring) * bpp, layer_pitch,
                                     layer_base + a * bpp, layer_pitch,
                                     CheckedMultiply(first_end - a, bpp),
                                     kv_heads, hipMemcpyDeviceToDevice, stream),
                    "failed to mirror a Flint ring snapshot piece");
  }
  const std::size_t second_start = std::max(a, static_cast<std::size_t>(ring));
  if (b > second_start) {
    ThrowOnHipError(
        hipMemcpy2DAsync(layer_base + (second_start - ring) * bpp, layer_pitch,
                         layer_base + second_start * bpp, layer_pitch,
                         CheckedMultiply(b - second_start, bpp), kv_heads,
                         hipMemcpyDeviceToDevice, stream),
        "failed to mirror a Flint ring snapshot piece");
  }
}

void QwenGpuArena::CastFlintRingRows(std::uint32_t valid_context) {
  // Ringed window layers cast only their live piece [base - kept, base)
  // (mirrored in the kernel); full layers cast [0, valid) at their base.
  const auto* fp32 =
      static_cast<const float*>(static_cast<const void*>(d_kv_cache));
  auto* fp16 = static_cast<__half*>(static_cast<void*>(d_glimmer_kv_f16));
  for (std::uint32_t layer = 0; layer < config_.FullAttentionLayerCount();
       ++layer) {
    const std::uint32_t window = config_.LayerSwaWindow(layer);
    const std::uint32_t kept =
        window != 0U ? SwaCompactKept(config_, layer, valid_context)
                     : valid_context;
    if (kept == 0U) {
      continue;
    }
    std::uint32_t row_begin = 0;
    std::uint32_t row_end = kept;
    std::uint32_t layer_context = max_context_;
    if (window != 0U) {
      const std::uint32_t base = core::ModelConfig::MirroredRingBase(
          valid_context, 2U * flint_ring_half_, window, flint_ring_half_);
      row_begin = base - kept;
      row_end = base;
      layer_context = 2U * flint_ring_half_;
    }
    const auto cast = LaunchGlimmerCastKvFp16Range(
        fp32 + LayerKvBase(layer), fp16 + LayerKvBase(layer), 1, layer_context,
        config_.num_key_value_heads, config_.head_dim, row_begin, row_end,
        stream, 0, 0, window != 0U ? flint_ring_half_ : 0U,
        GetAttentionKvPlaneElements());
    if (!cast.ok) {
      throw std::runtime_error(
          cast.error != nullptr ? cast.error : "glimmer fp16 kv cast failed");
    }
  }
}

void QwenGpuArena::QuantFlintRingRows(std::uint32_t valid_context) {
  const auto* fp32 =
      static_cast<const float*>(static_cast<const void*>(d_kv_cache));
  auto* values =
      static_cast<std::int8_t*>(static_cast<void*>(d_flint_kv8_values));
  auto* scales = static_cast<float*>(static_cast<void*>(d_flint_kv8_scales));
  for (std::uint32_t layer = 0; layer < config_.FullAttentionLayerCount();
       ++layer) {
    const std::uint32_t window = config_.LayerSwaWindow(layer);
    const std::uint32_t kept =
        window != 0U ? SwaCompactKept(config_, layer, valid_context)
                     : valid_context;
    if (kept == 0U) {
      continue;
    }
    std::uint32_t row_begin = 0;
    std::uint32_t row_end = kept;
    std::uint32_t layer_context = max_context_;
    if (window != 0U) {
      const std::uint32_t base = core::ModelConfig::MirroredRingBase(
          valid_context, 2U * flint_ring_half_, window, flint_ring_half_);
      row_begin = base - kept;
      row_end = base;
      layer_context = 2U * flint_ring_half_;
    }
    // The values plane holds one byte per fp32 element, the scales plane
    // one float per (row, kv head).
    const auto q8 = LaunchFlintKv8QuantRange(
        fp32 + LayerKvBase(layer), values + LayerKvBase(layer),
        scales + LayerKvBase(layer) / config_.head_dim, 1, layer_context,
        config_.num_key_value_heads, config_.head_dim, row_begin, row_end,
        stream, 0, 0, window != 0U ? flint_ring_half_ : 0U,
        GetAttentionKvPlaneElements(),
        GetAttentionKvPlaneElements() / config_.head_dim);
    if (!q8.ok) {
      throw std::runtime_error(
          q8.error != nullptr ? q8.error : "flint int8 kv quant range failed");
    }
  }
}

void QwenGpuArena::RestoreFlintRingRows(const std::uint8_t* k_rows,
                                        const std::uint8_t* v_rows,
                                        std::uint32_t valid_context) {
  const std::size_t kv_heads = config_.num_key_value_heads;
  const std::size_t bpp = CheckedMultiply(config_.head_dim, sizeof(float));
  const std::size_t source_pitch = CheckedMultiply(valid_context, bpp);
  const std::size_t plane_bytes =
      CheckedMultiply(GetAttentionKvPlaneElements(), sizeof(float));
  auto* destination =
      static_cast<std::uint8_t*>(static_cast<void*>(d_kv_cache));
  for (std::size_t plane = 0; plane < 2; ++plane) {
    for (std::uint32_t layer = 0; layer < config_.FullAttentionLayerCount();
         ++layer) {
      const std::uint32_t window = config_.LayerSwaWindow(layer);
      const std::uint32_t kept =
          window != 0U ? SwaCompactKept(config_, layer, valid_context)
                       : valid_context;
      if (kept == 0U)
        continue;
      std::size_t row = 0;
      std::size_t pitch = CheckedMultiply(max_context_, bpp);
      if (window != 0U) {
        row = core::ModelConfig::MirroredRingBase(valid_context,
                                                  2U * flint_ring_half_, window,
                                                  flint_ring_half_) -
              kept;
        pitch = CheckedMultiply(2U * flint_ring_half_, bpp);
      }
      ThrowOnHipError(
          hipMemcpy2DAsync(
              destination + plane * plane_bytes +
                  CheckedMultiply(LayerKvBase(layer), sizeof(float)) +
                  row * bpp,
              pitch,
              (plane == 0 ? k_rows : v_rows) +
                  CheckedMultiply(CheckedMultiply(layer, kv_heads),
                                  source_pitch) +
                  CheckedMultiply(valid_context - kept, bpp),
              source_pitch, CheckedMultiply(kept, bpp), kv_heads,
              hipMemcpyHostToDevice, stream),
          "failed to restore a compact Flint ring");
      if (window != 0U)
        MirrorFlintRingPiece(destination, plane, layer, row, kept, bpp, stream);
    }
  }
}

std::unique_ptr<QwenGpuSnapshot> QwenGpuArena::SaveSnapshot(
    std::uint32_t valid_context, const void* conv_source,
    const void* recurrent_source, bool resident) {
  if (resident && !LightSnapshotPayloadBytes(valid_context))
    throw std::logic_error("Qwen arena cannot keep resident snapshot rows");
  if (valid_context > max_context_) {
    throw std::length_error("Qwen snapshot exceeds the context length");
  }

  auto snapshot = std::unique_ptr<QwenGpuSnapshot>(new QwenGpuSnapshot());
  snapshot->resident_ = resident;
  const double timeline_start = core::CacheTimelineNowMs();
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
    snapshot->inkling_head_dim_ = config_.head_dim;
    snapshot->inkling_conv_bytes_ = CheckedMultiply(
        CheckedMultiply(static_cast<std::size_t>(config_.LoopSlotCount()),
                        models::inkling2::ConvStateFloats(config_)),
        sizeof(float));
    snapshot->inkling_ring_rows_ =
        std::min(valid_context, std::max(inkling_window_, 1U));
    snapshot->payload_bytes_ = resident
                                   ? *LightSnapshotPayloadBytes(valid_context)
                                   : SnapshotPayloadBytes(valid_context);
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
    // Full-slot rows: a segment of the rows past this arena's lineage that
    // shares the rows before it, or all rows (see the chassis branch below).
    const KvPlaneGeometry full_geometry =
        InklingFullGeometry(config_, inkling_kv_);
    std::shared_ptr<QwenGpuKvSegment> new_segment;
    if (full_halves != 0) {
      std::uint32_t begin = 0;
      auto base = resident ? LineagePrefix(valid_context, &begin)
                           : SnapshotBase(valid_context, &begin);
      if (!resident && base != nullptr && begin == valid_context &&
          base->end == valid_context) {
        snapshot->kv_ = std::move(base);
      } else {
        new_segment = std::make_shared<QwenGpuKvSegment>();
        new_segment->resident = resident;
        new_segment->begin = begin;
        new_segment->end = valid_context;
        new_segment->depth = base != nullptr ? base->depth + 1 : 1;
        if (resident)
          new_segment->behind = base;
        else
          new_segment->previous = std::move(base);
        const std::size_t positions = valid_context - begin;
        if (!resident && positions != 0)
          ThrowOnHipError(
              core::hip::StateMemory::Shared().Take(
                  &new_segment->rows,
                  CheckedMultiply(
                      2,
                      CheckedMultiply(
                          full_geometry.rows,
                          CheckedMultiply(positions,
                                          full_geometry.bytes_per_position)))),
              "failed to allocate inkling2 snapshot full KV");
        snapshot->kv_ = new_segment;
      }
    }
    snapshot->kv_plane_rows_ = full_geometry.rows;
    snapshot->kv_position_bytes_ = full_geometry.bytes_per_position;
    if (ring_halves != 0) {
      ThrowOnHipError(core::hip::StateMemory::Shared().Take(
                          &snapshot->d_inkling_ring_,
                          CheckedMultiply(ring_halves, sizeof(std::uint16_t))),
                      "failed to allocate inkling2 snapshot ring");
    }
    if (conv_floats != 0) {
      ThrowOnHipError(core::hip::StateMemory::Shared().Take(
                          &snapshot->d_inkling_conv_,
                          CheckedMultiply(conv_floats, sizeof(float))),
                      "failed to allocate inkling2 snapshot conv state");
    }
    ThrowOnHipError(hipStreamSynchronize(stream),
                    "failed to synchronize inkling2 snapshot capture");
    const double timeline_alloc = core::CacheTimelineNowMs();
    SnapshotTransfer transfer;
    if (!resident && new_segment != nullptr) {
      // One plane per kind: rows are the slots' head rows, pitched by the
      // live (source) and segment (target) row widths. The loop's planes
      // are F16, so every pitch and offset is in halves.
      CopyLiveRowsToSegment(transfer, full_geometry,
                            static_cast<const std::uint8_t*>(
                                static_cast<const void*>(d_inkling_kv)),
                            CheckedMultiply(inkling_kv_.full_plane_elements,
                                            sizeof(std::uint16_t)),
                            max_context_, new_segment->rows, *new_segment);
      const std::size_t copied_positions = valid_context - new_segment->begin;
      InklingSnapCopy(
          "full-KV",
          CheckedMultiply(
              2, CheckedMultiply(
                     full_geometry.rows,
                     CheckedMultiply(copied_positions,
                                     full_geometry.bytes_per_position))),
          valid_context);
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
    if (snapshot->kv_ != nullptr) {
      SetSnapshotLineage(snapshot->kv_, valid_context);
    }
    core::CacheTimeline(
        "event=snapshot_copy valid=%u from=%u bytes=%zu alloc_ms=%.3f "
        "copy_ms=%.3f",
        valid_context,
        new_segment != nullptr ? new_segment->begin : valid_context,
        snapshot->payload_bytes_, timeline_alloc - timeline_start,
        core::CacheTimelineNowMs() - timeline_alloc);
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

  if (config_.UsesCompactKvLayout()) {
    // GLIMMER: sliding layers keep a W-row ring and full layers max_context
    // rows. Save the trailing kept rows of every layer in position order
    // (head-major K then V) with each layer's start position and ring width.
    auto gl = MakeGlimmerRingLayout(config_, max_context_, valid_context,
                                    snapshot->attention_layers_);
    snapshot->glimmer_ring_ = true;
    snapshot->glimmer_plane_elements_ = gl.plane_elements;
    snapshot->glimmer_starts_ = gl.starts;
    snapshot->glimmer_kept_ = gl.kept;
    snapshot->glimmer_rows_ = gl.rows;
    snapshot->kv_elements_per_plane_ = gl.plane_elements;
    snapshot->payload_bytes_ =
        CheckedMultiply(CheckedMultiply(gl.plane_elements, 2), sizeof(float));
    if (snapshot->payload_bytes_ != SnapshotPayloadBytes(valid_context)) {
      throw std::logic_error("Glimmer snapshot payload size is invalid");
    }
    // SUPERROC_GLIMMER_SHARE_PREFIX=0 copies every row again.
    const char* flag = std::getenv("SUPERROC_GLIMMER_SHARE_PREFIX");
    const bool split =
        incremental_snapshots_ && valid_context &&
        (flag == nullptr || std::strcmp(flag, "0") != 0) &&
        std::count(gl.rows.begin(), gl.rows.end(), max_context_) > 0;
    std::uint32_t begin = 0;
    std::shared_ptr<QwenGpuKvSegment> delta;
    GlimmerRingLayout full;
    auto local = gl;
    if (split) {
      local = GlimmerPart(gl, max_context_, snapshot->kv_width_, false);
      auto base = SnapshotBase(valid_context, &begin);
      snapshot->kv_position_bytes_ = config_.head_dim * sizeof(float);
      if (begin == valid_context) {
        snapshot->kv_ = std::move(base);
      } else {
        full = GlimmerPart(gl, max_context_, snapshot->kv_width_, true, begin,
                           valid_context);
        delta = std::make_shared<QwenGpuKvSegment>();
        delta->begin = begin;
        delta->end = valid_context;
        delta->depth = base ? base->depth + 1 : 1;
        delta->previous = std::move(base);
        ThrowOnHipError(core::hip::StateMemory::Shared().Take(
                            &delta->rows, CheckedMultiply(full.plane_elements,
                                                          2 * sizeof(float))),
                        "failed to allocate Glimmer full rows");
        snapshot->kv_ = delta;
      }
    }
    const auto local_bytes =
        CheckedMultiply(local.plane_elements, 2 * sizeof(float));
    if (local_bytes)
      ThrowOnHipError(core::hip::StateMemory::Shared().Take(
                          &snapshot->d_glimmer_kv_, local_bytes),
                      "failed to allocate Glimmer snapshot KV");
    ThrowOnHipError(hipStreamSynchronize(stream),
                    "failed to synchronize Glimmer snapshot capture");
    const double timeline_alloc = core::CacheTimelineNowMs();
    if (snapshot->payload_bytes_) {
      if (!d_kv_cache)
        throw std::logic_error("Glimmer snapshot has no live KV cache");
      const auto gather = [&](const GlimmerRingLayout& part, void* dest) {
        GatherGlimmerRingPacked(config_, part.starts, part.kept, part.rows,
                                part.plane_elements, d_kv_cache,
                                GetAttentionKvPlaneElements(), dest, stream);
      };
      if (delta)
        gather(full, delta->rows);
      if (local_bytes)
        gather(local, snapshot->d_glimmer_kv_);
      ThrowOnHipError(hipStreamSynchronize(stream),
                      "failed to copy Glimmer snapshot");
    }
    SetSnapshotLineage(snapshot->kv_, valid_context);
    core::CacheTimeline(
        "event=snapshot_copy valid=%u from=%u bytes=%zu alloc_ms=%.3f "
        "copy_ms=%.3f",
        valid_context, begin,
        CheckedSum(local_bytes,
                   CheckedMultiply(full.plane_elements, 2 * sizeof(float))),
        timeline_alloc - timeline_start,
        core::CacheTimelineNowMs() - timeline_alloc);
    return snapshot;
  }
  // With the compact flag on an FP32 snapshot keeps per SWA layer only
  // the trailing window; kv_elements_per_plane_ keeps full-layout semantics
  // for the unchanged host compact path. The compact path has no int8 arm,
  // so kInt8 snapshots always take the full path below. A Flint mirrored
  // ring always saves window-compact: the live window rows of a window layer
  // sit in one piece [base - window, base), the older rows are gone.
  const bool swa_compact =
      (SnapshotSwaCompactEnabled() || flint_ring_half_ != 0U) &&
      !policy_.UsesFp16AttentionKv() && !policy_.UsesInt8AttentionKv();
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
  if (!resident)
    CheckedAdd(policy_.UsesFp16AttentionKv() ? kv_f16_bytes
               : policy_.UsesInt8AttentionKv()
                   ? CheckedSum(kv_i8_bytes, kv_scale_bytes)
                   : kv_f32_bytes,
               &snapshot->payload_bytes_);
  CheckedAdd(conv_bytes, &snapshot->payload_bytes_);
  CheckedAdd(deltanet_bytes, &snapshot->payload_bytes_);

  // Attention rows: a segment of the rows past this arena's lineage that
  // shares the rows before it, or all rows. Payload bytes stay the full
  // logical size either way.
  const KvPlaneGeometry kv_geometry = ChassisKvGeometry(config_, policy_);
  const KvPlaneGeometry scale_geometry = policy_.UsesInt8AttentionKv()
                                             ? ChassisScaleGeometry(config_)
                                             : KvPlaneGeometry{};

  std::shared_ptr<QwenGpuKvSegment> new_segment;
  std::shared_ptr<QwenGpuKvSegment> window_segment;
  // Incremental window-compact snapshot: the full layers' rows chain like
  // the rows of any incremental snapshot; the windows are copied whole.
  const bool compact_chain = swa_compact && incremental_snapshots_;
  const std::vector<std::uint32_t> full_layers =
      compact_chain ? CompactFullLayers(config_) : std::vector<std::uint32_t>{};
  const KvPlaneGeometry chain_geometry =
      compact_chain ? CompactFullGeometry(config_) : kv_geometry;
  const std::size_t kv_row_bytes_per_position = CheckedMultiply(
      CheckedMultiply(config_.num_key_value_heads, config_.head_dim),
      sizeof(float));
  std::size_t window_plane_bytes = 0;
  if (compact_chain) {
    for (std::uint32_t layer = 0; layer < snapshot->attention_layers_; ++layer)
      if (config_.LayerSwaWindow(layer) != 0)
        window_plane_bytes = CheckedSum(
            window_plane_bytes,
            CheckedMultiply(SwaCompactKept(config_, layer, valid_context),
                            kv_row_bytes_per_position));
    snapshot->compact_chain_ = true;
  }
  snapshot->kv_plane_rows_ = chain_geometry.rows;
  snapshot->kv_position_bytes_ = chain_geometry.bytes_per_position;
  if (kv_f32_bytes != 0) {
    std::uint32_t begin = 0;
    auto base = resident ? LineagePrefix(valid_context, &begin)
                : swa_compact && !compact_chain
                    ? nullptr
                    : SnapshotBase(valid_context, &begin);
    if (!resident && base != nullptr && begin == valid_context &&
        base->end == valid_context) {
      snapshot->kv_ = std::move(base);
    } else {
      new_segment = std::make_shared<QwenGpuKvSegment>();
      new_segment->resident = resident;
      new_segment->begin = begin;
      new_segment->end = valid_context;
      new_segment->depth = base != nullptr ? base->depth + 1 : 1;
      if (resident)
        new_segment->behind = base;
      else
        new_segment->previous = std::move(base);
      const std::size_t positions = valid_context - begin;
      const std::size_t row_bytes =
          swa_compact && !compact_chain
              ? kv_f32_bytes
              : CheckedMultiply(
                    2, CheckedMultiply(
                           chain_geometry.rows,
                           CheckedMultiply(positions,
                                           chain_geometry.bytes_per_position)));
      if (!resident && row_bytes != 0)
        ThrowOnHipError(core::hip::StateMemory::Shared().Take(
                            &new_segment->rows, row_bytes),
                        "failed to allocate Qwen snapshot KV");
      if (!resident && policy_.UsesInt8AttentionKv() && positions != 0)
        ThrowOnHipError(
            core::hip::StateMemory::Shared().Take(
                &new_segment->scales,
                CheckedMultiply(
                    2, CheckedMultiply(
                           scale_geometry.rows,
                           CheckedMultiply(
                               positions, scale_geometry.bytes_per_position)))),
            "failed to allocate Qwen int8 snapshot scales");
      snapshot->kv_ = new_segment;
    }
    if (compact_chain) {
      window_segment = std::make_shared<QwenGpuKvSegment>();
      window_segment->end = valid_context;
      if (window_plane_bytes != 0)
        ThrowOnHipError(
            core::hip::StateMemory::Shared().Take(
                &window_segment->rows, CheckedMultiply(window_plane_bytes, 2)),
            "failed to allocate Qwen snapshot KV windows");
      snapshot->kv_window_ = window_segment;
    }
  }
  ThrowOnHipError(
      core::hip::StateMemory::Shared().Take(&snapshot->d_ssm_conv_, conv_bytes),
      "failed to allocate Qwen convolution snapshot");
  ThrowOnHipError(core::hip::StateMemory::Shared().Take(
                      &snapshot->d_ssm_deltanet_, deltanet_bytes),
                  "failed to allocate Qwen DeltaNet snapshot");

  // The transfer runs on its own stream. Drain state updates queued on the
  // arena stream (rollback, replay) before reading them from the live buffer.
  assert(d_ssm_conv_state == d_ssm_conv_buffers_[live_recurrent_] &&
         d_ssm_deltanet_state == d_ssm_deltanet_buffers_[live_recurrent_]);
  ThrowOnHipError(hipStreamSynchronize(stream),
                  "failed to synchronize Qwen snapshot capture");
  const double timeline_alloc = core::CacheTimelineNowMs();
  SnapshotTransfer transfer;
  if (compact_chain && kv_f32_bytes != 0) {
    // f32 head-major live planes: layer L's KV-head rows start at row
    // L * kv_heads.
    const auto* source =
        static_cast<const std::uint8_t*>(static_cast<const void*>(d_kv_cache));
    const std::size_t kv_heads = config_.num_key_value_heads;
    const std::size_t bpp = chain_geometry.bytes_per_position;
    const auto source_pitch = CheckedMultiply(max_context_, bpp);
    const auto source_plane = CheckedMultiply(source_pitch, kv_geometry.rows);
    // Flint mirrored ring: window layers hold 2R rows at their own base, so
    // uniform layer strides do not address them; their window rows sit in one
    // piece [base - kept, base) with base from the end position.
    const std::uint32_t ring = flint_ring_half_;
    const std::size_t ring_plane =
        ring != 0U
            ? CheckedMultiply(GetAttentionKvPlaneElements(), sizeof(float))
            : source_plane;
    if (new_segment != nullptr && valid_context > new_segment->begin) {
      const std::size_t positions = valid_context - new_segment->begin;
      const std::size_t target_pitch = CheckedMultiply(positions, bpp);
      for (std::size_t plane = 0; plane < 2; ++plane)
        for (std::size_t k = 0; k < full_layers.size(); ++k) {
          const std::size_t live_base =
              ring != 0U
                  ? CheckedMultiply(LayerKvBase(full_layers[k]), sizeof(float))
                  : full_layers[k] * kv_heads * source_pitch;
          transfer.Copy2D(
              static_cast<std::uint8_t*>(new_segment->rows) +
                  SegmentPlaneOffset(*new_segment, chain_geometry, plane) +
                  k * kv_heads * target_pitch,
              target_pitch,
              source + plane * ring_plane + live_base +
                  CheckedMultiply(new_segment->begin, bpp),
              source_pitch, target_pitch, kv_heads, hipMemcpyDeviceToDevice);
        }
    }
    std::size_t offset = 0;
    for (std::uint32_t layer = 0; layer < snapshot->attention_layers_;
         ++layer) {
      const std::uint32_t window = config_.LayerSwaWindow(layer);
      if (window == 0)
        continue;
      const std::uint32_t kept = SwaCompactKept(config_, layer, valid_context);
      const std::size_t copy_bytes = CheckedMultiply(kept, bpp);
      std::size_t live_base =
          layer * kv_heads * source_pitch + (valid_context - kept) * bpp;
      std::size_t live_pitch = source_pitch;
      if (ring != 0U) {
        const std::uint32_t base = core::ModelConfig::MirroredRingBase(
            valid_context, 2U * ring, window, ring);
        live_base =
            CheckedSum(CheckedMultiply(LayerKvBase(layer), sizeof(float)),
                       CheckedMultiply(base - kept, bpp));
        live_pitch = CheckedMultiply(2U * ring, bpp);
      }
      for (std::size_t plane = 0; plane < 2; ++plane)
        transfer.Copy2D(static_cast<std::uint8_t*>(window_segment->rows) +
                            plane * window_plane_bytes + offset,
                        copy_bytes, source + plane * ring_plane + live_base,
                        live_pitch, copy_bytes, kv_heads,
                        hipMemcpyDeviceToDevice);
      offset += CheckedMultiply(kv_heads, copy_bytes);
    }
  } else if (!resident && new_segment != nullptr) {
    const auto* source = static_cast<const std::uint8_t*>(
        policy_.UsesFp16AttentionKv()   ? d_attention_kv_f16
        : policy_.UsesInt8AttentionKv() ? d_attention_kv_i8
                                        : static_cast<void*>(d_kv_cache));
    const auto source_pitch =
        CheckedMultiply(max_context_, kv_geometry.bytes_per_position);
    const auto source_plane = CheckedMultiply(source_pitch, kv_geometry.rows);
    if (swa_compact) {
      // Per layer, copy only positions [valid - kept, valid) into the
      // layer's compact block (full layers keep everything, as today). With
      // the mirrored ring the window rows sit at [base - kept, base), base
      // from the end position, at the layer's own base with 2R pitch.
      auto* destination = static_cast<std::uint8_t*>(new_segment->rows);
      const std::size_t kv_heads = config_.num_key_value_heads;
      const std::size_t row_bytes =
          CheckedMultiply(config_.head_dim, sizeof(float));
      const std::uint32_t ring = flint_ring_half_;
      const std::size_t ring_plane =
          ring != 0U
              ? CheckedMultiply(GetAttentionKvPlaneElements(), sizeof(float))
              : source_plane;
      for (std::size_t plane = 0; plane < 2; ++plane) {
        for (std::uint32_t layer = 0; layer < snapshot->attention_layers_;
             ++layer) {
          const std::uint32_t kept =
              SwaCompactKept(config_, layer, valid_context);
          if (kept == 0) {
            continue;
          }
          const std::size_t copy_bytes = CheckedMultiply(kept, row_bytes);
          std::size_t live_base = layer * kv_heads * source_pitch +
                                  (valid_context - kept) * row_bytes;
          std::size_t live_pitch = source_pitch;
          if (ring != 0U) {
            const std::uint32_t window = config_.LayerSwaWindow(layer);
            std::uint32_t src_row = valid_context - kept;
            if (window != 0U) {
              const std::uint32_t base = core::ModelConfig::MirroredRingBase(
                  valid_context, 2U * ring, window, ring);
              src_row = base - kept;
              live_pitch = CheckedMultiply(2U * ring, row_bytes);
            }
            live_base =
                CheckedSum(CheckedMultiply(LayerKvBase(layer), sizeof(float)),
                           CheckedMultiply(src_row, row_bytes));
          }
          transfer.Copy2D(
              destination + plane * snapshot->swa_plane_bytes_ +
                  static_cast<std::size_t>(snapshot->swa_plane_offsets_[layer]),
              copy_bytes, source + plane * ring_plane + live_base, live_pitch,
              copy_bytes, kv_heads, hipMemcpyDeviceToDevice);
        }
      }
    } else {
      CopyLiveRowsToSegment(transfer, kv_geometry, source, source_plane,
                            max_context_, new_segment->rows, *new_segment);
      if (policy_.UsesInt8AttentionKv())
        CopyLiveRowsToSegment(
            transfer, scale_geometry,
            static_cast<const std::uint8_t*>(d_attention_kv_scale),
            CheckedMultiply(CheckedMultiply(max_context_,
                                            scale_geometry.bytes_per_position),
                            scale_geometry.rows),
            max_context_, new_segment->scales, *new_segment);
    }
  }
  transfer.Copy(snapshot->d_ssm_conv_,
                conv_source != nullptr ? conv_source : d_ssm_conv_state,
                conv_bytes, hipMemcpyDeviceToDevice);
  transfer.Copy(
      snapshot->d_ssm_deltanet_,
      recurrent_source != nullptr ? recurrent_source : d_ssm_deltanet_state,
      deltanet_bytes, hipMemcpyDeviceToDevice);
  if (snapshot->kv_ != nullptr && (!swa_compact || compact_chain)) {
    SetSnapshotLineage(snapshot->kv_, valid_context);
  }
  core::CacheTimeline(
      "event=snapshot_copy valid=%u from=%u bytes=%zu alloc_ms=%.3f "
      "copy_ms=%.3f",
      valid_context,
      new_segment != nullptr ? new_segment->begin : valid_context,
      snapshot->payload_bytes_, timeline_alloc - timeline_start,
      core::CacheTimelineNowMs() - timeline_alloc);
  return snapshot;
}

// Rows and scales bytes one payload counts for a KV segment: the same
// formulas the capture above uses for payload_bytes_. Chained segments tile
// the snapshot's rows, so their bytes sum to the payload's KV part.
void QwenGpuSnapshot::AppendKvSegments(
    std::vector<std::pair<const void*, std::size_t>>& out) const {
  if (resident_)
    return;
  if (glimmer_ring_) {
    // A split-ring snapshot chains only the full-width layers' rows; the
    // kept windows live in its own buffer, never in the map.
    std::size_t full_layers = 0;
    for (const auto rows : glimmer_rows_) {
      if (rows == max_context_)
        ++full_layers;
    }
    for (auto* segment = kv_.get(); segment != nullptr;
         segment = segment->previous.get()) {
      const std::size_t positions = segment->end - segment->begin;
      out.emplace_back(
          segment, CheckedMultiply(
                       CheckedMultiply(CheckedMultiply(2, full_layers),
                                       CheckedMultiply(positions, kv_width_)),
                       sizeof(float)));
    }
    return;
  }
  if (compact_swa_ && !compact_chain_) {
    // One window-compact segment, never chained: the compact payload whole.
    if (kv_ != nullptr)
      out.emplace_back(kv_.get(), CheckedMultiply(swa_plane_bytes_, 2));
    return;
  }
  const std::size_t scale_bytes_per_position =
      kv_storage_ == QwenKvCacheStorage::kInt8
          ? CheckedMultiply(kv_width_ / kQwenQ8BlockSize, sizeof(std::uint16_t))
          : 0;
  for (auto* segment = kv_.get(); segment != nullptr;
       segment = segment->previous.get()) {
    const std::size_t positions = segment->end - segment->begin;
    std::size_t bytes = CheckedMultiply(
        2, CheckedMultiply(kv_plane_rows_,
                           CheckedMultiply(positions, kv_position_bytes_)));
    if (scale_bytes_per_position != 0) {
      bytes = CheckedSum(
          bytes,
          CheckedMultiply(
              2, CheckedMultiply(
                     kv_plane_rows_,
                     CheckedMultiply(positions, scale_bytes_per_position))));
    }
    out.emplace_back(segment, bytes);
  }
  if (kv_window_ != nullptr) {
    // Incremental window-compact: the full layers' rows chain above, every
    // sliding window is copied whole into this snapshot's own segment.
    std::size_t kept = 0;
    for (const auto window : swa_windows_) {
      if (window == 0)
        continue;
      kept =
          CheckedSum(kept, valid_context_ <= window ? valid_context_ : window);
    }
    out.emplace_back(
        kv_window_.get(),
        CheckedMultiply(CheckedMultiply(CheckedMultiply(2, kept), kv_width_),
                        sizeof(float)));
  }
}

void QwenGpuArena::RestoreSnapshot(const QwenGpuSnapshot& snapshot) {
  if (snapshot.Resident() && (!restore_skip_ || !HoldsSnapshotRows(snapshot)))
    throw std::runtime_error("Qwen snapshot rows are no longer resident");
  const double timeline_start = core::CacheTimelineNowMs();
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
    // Read before Reset drops the lineage.
    const bool holds_rows = restore_skip_ && HoldsSnapshotRows(snapshot);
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
    if (full_halves != 0 && !holds_rows) {
      if (snapshot.kv_ == nullptr) {
        throw std::invalid_argument("inkling2 snapshot has no full KV");
      }
      const KvPlaneGeometry geometry =
          InklingFullGeometry(config_, inkling_kv_);
      const auto views =
          KvSegmentViews(snapshot.kv_.get(), snapshot.valid_context_);
      CopyKvSegmentViews(
          views, false, geometry,
          static_cast<std::uint8_t*>(static_cast<void*>(d_inkling_kv)),
          CheckedMultiply(inkling_kv_.full_plane_elements,
                          sizeof(std::uint16_t)),
          max_context_, stream, hipMemcpyDeviceToDevice);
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
    SetSnapshotLineage(snapshot.kv_,
                       snapshot.kv_ != nullptr ? snapshot.valid_context_ : 0);
    if (holds_rows && !snapshot.Resident() && CacheCheckEnabled())
      CheckHeldRestore(snapshot);
    core::CacheTimeline("event=restore_copy valid=%u skip_rows=%d ms=%.3f",
                        snapshot.valid_context_, holds_rows ? 1 : 0,
                        core::CacheTimelineNowMs() - timeline_start);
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
  if (config_.UsesCompactKvLayout() || snapshot.glimmer_ring_) {
    if (!config_.UsesCompactKvLayout() || !snapshot.glimmer_ring_) {
      throw std::invalid_argument(
          "Glimmer ring snapshot does not match the arena");
    }
    if (snapshot.glimmer_starts_.size() != attention_layers ||
        snapshot.glimmer_kept_.size() != attention_layers ||
        snapshot.glimmer_rows_.size() != attention_layers) {
      throw std::invalid_argument("Glimmer ring snapshot metadata is invalid");
    }
    const auto expected = MakeGlimmerRingLayout(
        config_, max_context_, snapshot.valid_context_, attention_layers);
    if (snapshot.glimmer_plane_elements_ != expected.plane_elements ||
        snapshot.glimmer_starts_ != expected.starts ||
        snapshot.glimmer_kept_ != expected.kept ||
        snapshot.glimmer_rows_ != expected.rows ||
        snapshot.payload_bytes_ !=
            CheckedMultiply(CheckedMultiply(expected.plane_elements, 2),
                            sizeof(float)) ||
        (expected.plane_elements && !snapshot.kv_ && !snapshot.d_glimmer_kv_)) {
      throw std::invalid_argument("Glimmer ring snapshot geometry is invalid");
    }
    Reset();
    if (expected.plane_elements != 0) {
      const std::size_t live_plane = GetAttentionKvPlaneElements();
      const auto scatter = [&](const GlimmerRingLayout& part, const void* src) {
        if (!part.plane_elements)
          return;
        if (!src)
          throw std::invalid_argument("missing Glimmer snapshot storage");
        ScatterGlimmerRingPacked(
            src, hipMemcpyDeviceToDevice, config_, part.starts, part.kept,
            part.rows, part.plane_elements, d_kv_cache, live_plane, stream);
      };
      if (snapshot.kv_) {
        if (snapshot.max_context_ != max_context_ ||
            snapshot.kv_position_bytes_ != config_.head_dim * sizeof(float))
          throw std::invalid_argument("Glimmer segment geometry mismatch");
        for (const auto& v :
             KvSegmentViews(snapshot.kv_.get(), snapshot.valid_context_))
          scatter(GlimmerPart(expected, max_context_, snapshot.kv_width_, true,
                              v.from, v.to),
                  v.segment->rows);
        scatter(GlimmerPart(expected, max_context_, snapshot.kv_width_, false),
                snapshot.d_glimmer_kv_);
      } else {
        scatter(expected, snapshot.d_glimmer_kv_);
      }
      RebuildGlimmerAuxPlanes(config_, max_context_, snapshot.valid_context_,
                              snapshot.glimmer_rows_, d_kv_cache,
                              d_glimmer_kv_f16, d_flint_kv8_values,
                              d_flint_kv8_scales, live_plane, stream);
      ThrowOnHipError(hipStreamSynchronize(stream),
                      "failed to synchronize Glimmer snapshot restore");
    }
    SetSnapshotLineage(snapshot.kv_, snapshot.valid_context_);
    core::CacheTimeline("event=restore_copy valid=%u skip_rows=0 ms=%.3f",
                        snapshot.valid_context_,
                        core::CacheTimelineNowMs() - timeline_start);
    return;
  }
  // A compact snapshot is refused when the flag is off or its window
  // list does not match the arena. A Flint mirrored-ring arena also accepts
  // the other shape: a full snapshot of today restores into a ring state (its
  // window rows land in the ring piece) and a ring-compact snapshot restores
  // into a linear state (its window rows land at their positions).
  const bool swa_compact = SnapshotSwaCompactEnabled() &&
                           !policy_.UsesFp16AttentionKv() &&
                           !policy_.UsesInt8AttentionKv();
  const bool ring = flint_ring_half_ != 0U;
  if (!ring && snapshot.compact_swa_ != swa_compact) {
    throw std::invalid_argument(
        "Qwen snapshot compact flag does not match the arena");
  }
  const bool restore_compact = snapshot.compact_swa_ && (swa_compact || ring);
  if (restore_compact) {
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

  // Read before Reset drops the lineage.
  const bool holds_rows = restore_skip_ && HoldsSnapshotRows(snapshot);
  // HoldsSnapshotRows walks the full layers' chain only, but a rewritten row
  // is one of every layer, so held rows are held in the window layers too,
  // except the rows an earlier compact restore cleared: those below (valid -
  // window) of its own position, which an older snapshot's windows may need.
  // A ringed window layer never holds its rows: the mirror writes move them
  // on every pass, so the windows are always recopied.
  const std::uint32_t windows_restored_at = window_rows_restored_at_;
  const bool holds_windows = !ring && holds_rows && !CacheSkipRowsOnly() &&
                             (!snapshot.compact_chain_ ||
                              snapshot.valid_context_ >= windows_restored_at);
  Reset();
  if (swa_compact)
    window_rows_restored_at_ =
        holds_windows ? windows_restored_at : snapshot.valid_context_;
  const std::size_t kv_f32_bytes = CheckedMultiply(
      CheckedMultiply(snapshot.kv_elements_per_plane_, 2), sizeof(float));
  if (kv_f32_bytes != 0 && snapshot.compact_chain_) {
    // Incremental window-compact snapshot: the full layers' rows from the
    // chain (unless this arena holds them), each window to its positions
    // with the never-read-again prefix cleared, as a compact restore does.
    if (snapshot.kv_ == nullptr || snapshot.kv_window_ == nullptr) {
      throw std::invalid_argument("Qwen snapshot has no KV rows");
    }
    const KvPlaneGeometry geometry = ChassisKvGeometry(config_, policy_);
    const KvPlaneGeometry chain = CompactFullGeometry(config_);
    const std::vector<std::uint32_t> full_layers = CompactFullLayers(config_);
    const std::size_t kv_heads = config_.num_key_value_heads;
    const std::size_t bpp = chain.bytes_per_position;
    const auto target_pitch = CheckedMultiply(max_context_, bpp);
    const auto target_plane = CheckedMultiply(target_pitch, geometry.rows);
    // Flint mirrored ring: the live layout is compact (window layers hold 2R
    // rows), so layer offsets and the V-half plane come from the ring
    // geometry; window rows land in [base - kept, base) and are mirrored.
    const std::size_t ring_target_plane =
        ring ? CheckedMultiply(GetAttentionKvPlaneElements(), sizeof(float))
             : target_plane;
    auto* destination =
        static_cast<std::uint8_t*>(static_cast<void*>(d_kv_cache));
    if (!holds_rows) {
      for (const auto& view :
           KvSegmentViews(snapshot.kv_.get(), snapshot.valid_context_)) {
        const std::size_t positions = view.segment->end - view.segment->begin;
        const std::size_t source_pitch = CheckedMultiply(positions, bpp);
        const std::size_t width = CheckedMultiply(view.to - view.from, bpp);
        const std::size_t skip =
            CheckedMultiply(view.from - view.segment->begin, bpp);
        for (std::size_t plane = 0; plane < 2; ++plane)
          for (std::size_t k = 0; k < full_layers.size(); ++k) {
            const std::size_t live_base =
                ring ? CheckedMultiply(LayerKvBase(full_layers[k]),
                                       sizeof(float))
                     : full_layers[k] * kv_heads * target_pitch;
            ThrowOnHipError(
                hipMemcpy2DAsync(
                    destination + plane * ring_target_plane + live_base +
                        CheckedMultiply(view.from, bpp),
                    target_pitch,
                    static_cast<const std::uint8_t*>(view.segment->rows) +
                        SegmentPlaneOffset(*view.segment, chain, plane) +
                        k * kv_heads * source_pitch + skip,
                    source_pitch, width, kv_heads, hipMemcpyDeviceToDevice,
                    stream),
                "failed to restore Qwen KV snapshot rows");
          }
      }
    }
    // A held state keeps its windows too; the rows before them are never
    // read again, so they need no clearing either. A ringed window layer
    // never holds its rows (holds_windows is false above): the prefix is not
    // cleared, it is simply never read, and every restored row is mirrored.
    const bool windows_held = holds_windows;
    std::size_t window_plane_bytes = 0;
    for (std::uint32_t layer = 0; layer < attention_layers && !windows_held;
         ++layer)
      if (config_.LayerSwaWindow(layer) != 0)
        window_plane_bytes = CheckedSum(
            window_plane_bytes,
            CheckedMultiply(
                SwaCompactKept(config_, layer, snapshot.valid_context_),
                CheckedMultiply(kv_heads, bpp)));
    std::size_t offset = 0;
    for (std::uint32_t layer = 0; layer < attention_layers && !windows_held;
         ++layer) {
      const std::uint32_t window = config_.LayerSwaWindow(layer);
      if (window == 0)
        continue;
      const std::uint32_t kept =
          SwaCompactKept(config_, layer, snapshot.valid_context_);
      const std::size_t copy_bytes = CheckedMultiply(kept, bpp);
      std::size_t layer_pitch = target_pitch;
      std::size_t dst_row = snapshot.valid_context_ - kept;
      if (ring) {
        const std::uint32_t base = core::ModelConfig::MirroredRingBase(
            snapshot.valid_context_, 2U * flint_ring_half_, window,
            flint_ring_half_);
        dst_row = base - kept;
        layer_pitch = CheckedMultiply(2U * flint_ring_half_, bpp);
      }
      for (std::size_t plane = 0; plane < 2; ++plane) {
        auto* layer_base =
            destination + plane * ring_target_plane +
            (ring ? CheckedMultiply(LayerKvBase(layer), sizeof(float))
                  : layer * kv_heads * target_pitch);
        ThrowOnHipError(
            hipMemcpy2DAsync(
                layer_base + dst_row * bpp, layer_pitch,
                static_cast<const std::uint8_t*>(snapshot.kv_window_->rows) +
                    plane * window_plane_bytes + offset,
                copy_bytes, copy_bytes, kv_heads, hipMemcpyDeviceToDevice,
                stream),
            "failed to restore Qwen compact KV snapshot");
        if (ring) {
          MirrorFlintRingPiece(destination, plane, layer, dst_row, kept, bpp,
                               stream);
        } else if (kept < snapshot.valid_context_) {
          ThrowOnHipError(
              hipMemset2DAsync(layer_base, target_pitch, 0,
                               (snapshot.valid_context_ - kept) * bpp, kv_heads,
                               stream),
              "failed to clear Qwen compact KV prefix");
        }
      }
      offset += CheckedMultiply(kv_heads, copy_bytes);
    }
  } else if (kv_f32_bytes != 0 && !holds_rows) {
    if (snapshot.kv_ == nullptr) {
      throw std::invalid_argument("Qwen snapshot has no KV rows");
    }
    const KvPlaneGeometry geometry = ChassisKvGeometry(config_, policy_);
    const auto target_pitch =
        CheckedMultiply(max_context_, geometry.bytes_per_position);
    const auto target_plane = CheckedMultiply(target_pitch, geometry.rows);
    auto* destination = static_cast<std::uint8_t*>(
        policy_.UsesFp16AttentionKv()   ? d_attention_kv_f16
        : policy_.UsesInt8AttentionKv() ? d_attention_kv_i8
                                        : static_cast<void*>(d_kv_cache));
    if (restore_compact) {
      // Copy each kept window back to its original positions and
      // zero-fill the never-read-again prefix [0, valid - kept). Positions
      // from a future p >= valid read only keys > p - window >= valid - kept.
      // With the mirrored ring the windows land in [base - kept, base) at
      // the layer's own base and are mirrored; the prefix needs no clearing.
      const std::size_t kv_heads = config_.num_key_value_heads;
      const std::size_t row_bytes =
          CheckedMultiply(config_.head_dim, sizeof(float));
      const std::size_t ring_target_plane =
          ring ? CheckedMultiply(GetAttentionKvPlaneElements(), sizeof(float))
               : target_plane;
      for (std::size_t plane = 0; plane < 2; ++plane) {
        for (std::uint32_t layer = 0; layer < attention_layers; ++layer) {
          const std::uint32_t kept =
              SwaCompactKept(config_, layer, snapshot.valid_context_);
          if (kept == 0) {
            continue;
          }
          const std::size_t copy_bytes = CheckedMultiply(kept, row_bytes);
          std::size_t dst_row = snapshot.valid_context_ - kept;
          std::size_t layer_pitch = target_pitch;
          if (ring) {
            const std::uint32_t window = config_.LayerSwaWindow(layer);
            if (window != 0U) {
              const std::uint32_t base = core::ModelConfig::MirroredRingBase(
                  snapshot.valid_context_, 2U * flint_ring_half_, window,
                  flint_ring_half_);
              dst_row = base - kept;
              layer_pitch = CheckedMultiply(2U * flint_ring_half_, row_bytes);
            }
          }
          auto* layer_base =
              destination + plane * ring_target_plane +
              (ring ? CheckedMultiply(LayerKvBase(layer), sizeof(float))
                    : layer * kv_heads * target_pitch);
          const auto* block_source =
              static_cast<const std::uint8_t*>(snapshot.kv_->rows) +
              plane * snapshot.swa_plane_bytes_ +
              static_cast<std::size_t>(snapshot.swa_plane_offsets_[layer]);
          ThrowOnHipError(
              hipMemcpy2DAsync(layer_base + dst_row * row_bytes, layer_pitch,
                               block_source, copy_bytes, copy_bytes, kv_heads,
                               hipMemcpyDeviceToDevice, stream),
              "failed to restore Qwen compact KV snapshot");
          if (ring && config_.LayerSwaWindow(layer) != 0U) {
            MirrorFlintRingPiece(destination, plane, layer, dst_row, kept,
                                 row_bytes, stream);
          } else if (kept < snapshot.valid_context_) {
            ThrowOnHipError(
                hipMemset2DAsync(layer_base, target_pitch, 0,
                                 (snapshot.valid_context_ - kept) * row_bytes,
                                 kv_heads, stream),
                "failed to clear Qwen compact KV prefix");
          }
        }
      }
    } else if (ring) {
      // Full snapshot into a ring state: full layers land at their own base,
      // each window layer's tail [valid - kept, valid) lands in its ring
      // piece and is mirrored. Older window rows are never read again.
      const std::size_t kv_heads = config_.num_key_value_heads;
      const std::size_t row_bytes =
          CheckedMultiply(config_.head_dim, sizeof(float));
      const std::size_t ring_target_plane =
          CheckedMultiply(GetAttentionKvPlaneElements(), sizeof(float));
      const KvPlaneGeometry geometry = ChassisKvGeometry(config_, policy_);
      const std::size_t bpp = geometry.bytes_per_position;
      const auto views =
          KvSegmentViews(snapshot.kv_.get(), snapshot.valid_context_);
      for (std::uint32_t layer = 0; layer < attention_layers; ++layer) {
        const std::uint32_t window = config_.LayerSwaWindow(layer);
        const std::uint32_t kept =
            window != 0U
                ? SwaCompactKept(config_, layer, snapshot.valid_context_)
                : snapshot.valid_context_;
        std::size_t dst_row = 0;
        std::size_t layer_pitch = target_pitch;
        if (window != 0U) {
          const std::uint32_t base = core::ModelConfig::MirroredRingBase(
              snapshot.valid_context_, 2U * flint_ring_half_, window,
              flint_ring_half_);
          dst_row = base - kept;
          layer_pitch = CheckedMultiply(2U * flint_ring_half_, bpp);
        }
        auto* layer_base = destination + LayerKvBase(layer) * sizeof(float);
        const std::uint32_t want_from =
            window != 0U ? snapshot.valid_context_ - kept : 0U;
        for (const auto& view : views) {
          const std::uint32_t from = std::max(view.from, want_from);
          const std::uint32_t to = std::min(view.to, snapshot.valid_context_);
          if (from >= to) {
            continue;
          }
          const std::size_t positions = view.segment->end - view.segment->begin;
          const std::size_t source_pitch = CheckedMultiply(positions, bpp);
          const std::size_t width = CheckedMultiply(to - from, bpp);
          for (std::size_t plane = 0; plane < 2; ++plane) {
            ThrowOnHipError(
                hipMemcpy2DAsync(
                    layer_base + plane * ring_target_plane +
                        (dst_row + (from - want_from)) * bpp,
                    layer_pitch,
                    static_cast<const std::uint8_t*>(view.segment->rows) +
                        SegmentPlaneOffset(*view.segment, geometry, plane) +
                        layer * kv_heads * source_pitch +
                        CheckedMultiply(from - view.segment->begin, bpp),
                    source_pitch, width, kv_heads, hipMemcpyDeviceToDevice,
                    stream),
                "failed to restore Qwen KV snapshot rows into the ring");
          }
        }
        if (window != 0U) {
          for (std::size_t plane = 0; plane < 2; ++plane) {
            MirrorFlintRingPiece(destination, plane, layer, dst_row, kept, bpp,
                                 stream);
          }
        }
      }
    } else {
      const auto views =
          KvSegmentViews(snapshot.kv_.get(), snapshot.valid_context_);
      CopyKvSegmentViews(views, false, geometry, destination, target_plane,
                         max_context_, stream, hipMemcpyDeviceToDevice);
      if (policy_.UsesInt8AttentionKv()) {
        const KvPlaneGeometry scales = ChassisScaleGeometry(config_);
        CopyKvSegmentViews(
            views, true, scales,
            static_cast<std::uint8_t*>(d_attention_kv_scale),
            CheckedMultiply(
                CheckedMultiply(max_context_, scales.bytes_per_position),
                scales.rows),
            max_context_, stream, hipMemcpyDeviceToDevice);
      }
    }
  }
  if (core::CacheTimelineEnabled())
    ThrowOnHipError(hipStreamSynchronize(stream),
                    "failed to synchronize Qwen snapshot restore");
  const double timeline_rows = core::CacheTimelineNowMs();
  // Flint with its WMMA prompt pass (FLINT_WMMA not "0") writes the fp16
  // plane with every fp32 row it writes (prompt passes cast their rows,
  // decode writes both) or casts the whole prefix before a prompt pass reads
  // it, so a held state's plane already is the cast of its held rows.
  const bool fp16_plane_held =
      holds_windows && config_.flint && FlintPromptPassWritesFp16Plane();
  if (fp16_plane_held && d_glimmer_kv_f16 != nullptr) {
    glimmer_kv_f16_valid_rows_ = snapshot.valid_context_;
  } else if (d_glimmer_kv_f16 != nullptr && d_kv_cache != nullptr) {
    // Snapshot restored the fp32 reference. Rebuild the fp16 plane's
    // valid rows from it (remaps head-major to token-major).
    if (ring) {
      CastFlintRingRows(snapshot.valid_context_);
    } else {
      const auto cast = LaunchGlimmerCastKvFp16(
          d_kv_cache, d_glimmer_kv_f16, attention_layers, max_context_,
          config_.num_key_value_heads, config_.head_dim,
          snapshot.valid_context_, stream);
      if (!cast.ok) {
        throw std::runtime_error(
            cast.error != nullptr ? cast.error : "glimmer fp16 kv cast failed");
      }
    }
    glimmer_kv_f16_valid_rows_ = snapshot.valid_context_;
  }
  // K2 int8: snapshot restored the fp32 reference. Requantize the valid rows
  // from it (remaps head-major to token-major).
  if (d_flint_kv8_values != nullptr && d_flint_kv8_scales != nullptr &&
      d_kv_cache != nullptr) {
    if (ring) {
      QuantFlintRingRows(snapshot.valid_context_);
    } else {
      const auto q8 = LaunchFlintKv8QuantRange(
          d_kv_cache, d_flint_kv8_values, d_flint_kv8_scales, attention_layers,
          max_context_, config_.num_key_value_heads, config_.head_dim, 0,
          snapshot.valid_context_, stream);
      if (!q8.ok) {
        throw std::runtime_error(q8.error != nullptr
                                     ? q8.error
                                     : "flint int8 kv quant range failed");
      }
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
  if ((!snapshot.compact_swa_ || snapshot.compact_chain_) &&
      snapshot.kv_ != nullptr) {
    SetSnapshotLineage(snapshot.kv_, snapshot.valid_context_);
  }
  if (holds_rows && !snapshot.Resident() && CacheCheckEnabled())
    CheckHeldRestore(snapshot);
  core::CacheTimeline(
      "event=restore_copy valid=%u skip_rows=%d rows_ms=%.3f ms=%.3f",
      snapshot.valid_context_, holds_rows ? 1 : 0,
      timeline_rows - timeline_start,
      core::CacheTimelineNowMs() - timeline_start);
}

void QwenGpuArena::CheckHeldRestore(const QwenGpuSnapshot& snapshot) {
  // A whole copy of the live state must have the snapshot's bytes.
  const auto lineage = kv_lineage_;
  const auto lineage_rows = kv_lineage_rows_;
  const bool incremental = std::exchange(incremental_snapshots_, false);
  const auto live = SaveSnapshot(snapshot.valid_context_);
  incremental_snapshots_ = incremental;
  SetSnapshotLineage(lineage, lineage_rows);
  live->vision_layout_ = snapshot.vision_layout_;
  std::vector<std::uint8_t> held(live->CompactPayloadBytes());
  std::vector<std::uint8_t> saved(snapshot.CompactPayloadBytes());
  live->SerializeCompact(held);
  snapshot.SerializeCompact(saved);
  if (held != saved)
    throw std::runtime_error(
        "the rows kept for a restore at " +
        std::to_string(snapshot.valid_context_) +
        " tokens differ from the snapshot: a write to them was not reported "
        "(ClipSnapshotLineage)");
  core::CacheTimeline("event=restore_check valid=%u bytes=%zu same=1",
                      snapshot.valid_context_, saved.size());
}

void QwenGpuArena::RestoreCompactSnapshot(
    std::span<const std::uint8_t> payload,
    std::uint32_t expected_valid_context) {
  if (config_.UsesCompactKvLayout()) {
    const auto compact = ParseGlimmerCompactLayout(payload);
    const std::uint32_t attention_layers = config_.FullAttentionLayerCount();
    const std::uint32_t kv_width =
        config_.num_key_value_heads * config_.head_dim;
    if (compact.valid_context != expected_valid_context ||
        compact.valid_context > max_context_ ||
        compact.attention_layers != attention_layers ||
        compact.kv_width != kv_width || compact.max_context != max_context_ ||
        compact.kv_storage != policy_.kv_cache_storage ||
        compact.recurrent_state_storage != policy_.recurrent_state_storage) {
      throw std::invalid_argument(
          "Glimmer compact snapshot is incompatible with the arena");
    }
    const auto expected = MakeGlimmerRingLayout(
        config_, max_context_, compact.valid_context, attention_layers);
    if (compact.plane_elements != expected.plane_elements ||
        compact.starts != expected.starts || compact.kept != expected.kept ||
        compact.rows != expected.rows) {
      throw std::invalid_argument(
          "Glimmer compact snapshot geometry is invalid");
    }
    Reset();
    if (compact.plane_elements != 0) {
      if (d_kv_cache == nullptr) {
        throw std::invalid_argument(
            "Glimmer compact snapshot has no live KV cache");
      }
      const std::size_t live_plane = GetAttentionKvPlaneElements();
      ScatterGlimmerRingPacked(
          payload.data() + compact.k_offset, hipMemcpyHostToDevice, config_,
          compact.starts, compact.kept, compact.rows, compact.plane_elements,
          d_kv_cache, live_plane, stream);
      RebuildGlimmerAuxPlanes(config_, max_context_, compact.valid_context,
                              compact.rows, d_kv_cache, d_glimmer_kv_f16,
                              d_flint_kv8_values, d_flint_kv8_scales,
                              live_plane, stream);
    }
    ThrowOnHipError(hipStreamSynchronize(stream),
                    "failed to synchronize Glimmer compact snapshot restore");
    return;
  }
  if (config_.inkling2) {
    if (payload.size() < kCompactSnapshotHeaderBytes ||
        !std::equal(kCompactSnapshotMagic.begin(), kCompactSnapshotMagic.end(),
                    payload.begin()) ||
        GetLittleEndian<std::uint32_t>(payload, 8) != kCompactSnapshotVersion ||
        GetLittleEndian<std::uint32_t>(payload, 12) !=
            kCompactSnapshotHeaderBytes ||
        GetLittleEndian<std::uint32_t>(payload, 72) != 0 ||
        GetLittleEndian<std::uint32_t>(payload, 76) != 0) {
      throw std::invalid_argument(
          "inkling2 compact snapshot header is invalid");
    }
    // The loop's planes are F16 and its conv state is F32; every other
    // geometry field must equal what this arena was built with (the row
    // totals encode the window, the prompt chunk and the slot split).
    const auto geometry =
        models::inkling2::KvGeometryFor(config_, max_context_, inkling_window_);
    const std::uint32_t full_slots =
        GetLittleEndian<std::uint32_t>(payload, 16);
    const std::uint32_t local_slots =
        GetLittleEndian<std::uint32_t>(payload, 40);
    const std::uint32_t head_dim = GetLittleEndian<std::uint32_t>(payload, 48);
    const std::uint32_t kv_width = GetLittleEndian<std::uint32_t>(payload, 20);
    const std::uint32_t max_context =
        GetLittleEndian<std::uint32_t>(payload, 24);
    const std::uint32_t valid_context =
        GetLittleEndian<std::uint32_t>(payload, 28);
    const auto sections = MakeInklingCompactSections(
        full_slots, local_slots, kv_width, valid_context, inkling_window_,
        head_dim,
        CheckedMultiply(
            CheckedMultiply(static_cast<std::size_t>(config_.LoopSlotCount()),
                            models::inkling2::ConvStateFloats(config_)),
            sizeof(float)));
    if (full_slots != geometry.full_slots ||
        local_slots != geometry.local_slots || head_dim != config_.head_dim ||
        kv_width != config_.num_key_value_heads * config_.head_dim ||
        max_context != max_context_ ||
        valid_context != expected_valid_context ||
        valid_context > max_context_ ||
        GetLittleEndian<std::uint32_t>(payload, 32) !=
            static_cast<std::uint32_t>(QwenKvCacheStorage::kFp16) ||
        GetLittleEndian<std::uint32_t>(payload, 36) !=
            static_cast<std::uint32_t>(QwenRecurrentStateStorage::kFp32) ||
        GetLittleEndian<std::uint32_t>(payload, 56) != 0 ||
        sections.total_bytes != payload.size() ||
        sections.total_bytes !=
            CheckedSum(sections.conv_offset,
                       CheckedMultiply(
                           static_cast<std::size_t>(config_.LoopSlotCount()),
                           CheckedMultiply(
                               static_cast<std::size_t>(
                                   models::inkling2::ConvStateFloats(config_)),
                               sizeof(float))))) {
      throw std::invalid_argument(
          "inkling2 compact snapshot does not belong to this arena");
    }
    Reset();
    const std::size_t full_rows_bytes =
        sections.full_v_offset - sections.full_k_offset;
    if (full_rows_bytes != 0) {
      // The full slots' rows [0, valid): the payload packs each (slot, head)
      // row's positions [0, valid) contiguously, while the live plane keeps
      // max_context positions per row. Scatter with the live stride — the
      // same placement the segment-chain restore computes — so the resumed
      // walk reads bit-identical history.
      const std::size_t full_row_bytes =
          CheckedMultiply(head_dim, sizeof(std::uint16_t));
      const std::size_t live_pitch = CheckedMultiply(
          static_cast<std::size_t>(max_context_), full_row_bytes);
      const std::size_t packed_pitch = CheckedMultiply(
          static_cast<std::size_t>(valid_context), full_row_bytes);
      const std::size_t full_plane_rows = CheckedMultiply(
          static_cast<std::size_t>(full_slots), kv_width / head_dim);
      const std::size_t full_plane_bytes =
          CheckedMultiply(geometry.full_plane_elements, sizeof(std::uint16_t));
      for (std::size_t plane = 0; plane < 2; ++plane) {
        void* plane_destination =
            static_cast<std::uint8_t*>(static_cast<void*>(d_inkling_kv)) +
            plane * full_plane_bytes;
        const std::uint8_t* plane_source =
            payload.data() +
            (plane == 0 ? sections.full_k_offset : sections.full_v_offset);
        ThrowOnHipError(
            hipMemcpy2DAsync(plane_destination, live_pitch, plane_source,
                             packed_pitch, packed_pitch, full_plane_rows,
                             hipMemcpyHostToDevice, stream),
            "failed to restore inkling2 compact snapshot full rows");
      }
    }
    // The local slots' ring rows: scatter the saved span back onto the same
    // ring rows it was gathered from (position p returns to row p % window).
    const std::size_t ring_rows_bytes =
        sections.ring_v_offset - sections.ring_k_offset;
    if (ring_rows_bytes != 0) {
      if (d_inkling_kv == nullptr || inkling_kv_.local_plane_elements == 0) {
        throw std::invalid_argument("inkling2 compact snapshot has no ring");
      }
      const std::uint32_t saved_rows =
          std::min(valid_context, std::max(inkling_window_, 1U));
      const std::uint32_t ring_rows =
          models::inkling2::KvLocalPlaneRows(inkling_window_);
      const std::uint32_t start = valid_context - saved_rows;
      const std::uint32_t start_mod = start % ring_rows;
      const std::uint32_t first_rows =
          std::min(saved_rows, ring_rows - start_mod);
      const std::uint32_t second_rows = saved_rows - first_rows;
      const std::size_t row_bytes = CheckedMultiply(
          static_cast<std::size_t>(head_dim), sizeof(std::uint16_t));
      const std::size_t live_pitch = CheckedMultiply(ring_rows, row_bytes);
      const std::size_t compact_pitch = CheckedMultiply(saved_rows, row_bytes);
      // The ring rows are the (slot, head) pairs: slots x KV heads.
      const std::size_t slot_head_rows = CheckedMultiply(
          static_cast<std::size_t>(local_slots), kv_width / head_dim);
      const std::size_t compact_plane_bytes = CheckedMultiply(
          CheckedMultiply(slot_head_rows, saved_rows), row_bytes);
      const std::size_t live_plane_bytes = CheckedMultiply(
          inkling_kv_.local_plane_elements, sizeof(std::uint16_t));
      auto* ring_dest_base =
          static_cast<std::uint8_t*>(static_cast<void*>(d_inkling_kv)) +
          2 * inkling_kv_.full_plane_elements * sizeof(std::uint16_t);
      const auto* ring_source_base = payload.data() + sections.ring_k_offset;
      for (std::size_t plane = 0; plane < 2; ++plane) {
        std::uint8_t* plane_dest = ring_dest_base + plane * live_plane_bytes;
        const std::uint8_t* plane_source =
            ring_source_base + plane * compact_plane_bytes;
        ThrowOnHipError(
            hipMemcpy2DAsync(plane_dest + start_mod * row_bytes, live_pitch,
                             plane_source, compact_pitch,
                             CheckedMultiply(first_rows, row_bytes),
                             slot_head_rows, hipMemcpyHostToDevice, stream),
            "failed to restore inkling2 compact snapshot ring rows");
        if (second_rows != 0) {
          ThrowOnHipError(
              hipMemcpy2DAsync(
                  plane_dest, live_pitch, plane_source + first_rows * row_bytes,
                  compact_pitch, CheckedMultiply(second_rows, row_bytes),
                  slot_head_rows, hipMemcpyHostToDevice, stream),
              "failed to restore inkling2 compact snapshot ring rows");
        }
      }
    }
    // The per-slot conv state, restored whole.
    if (sections.conv_bytes != 0) {
      if (d_inkling_conv == nullptr) {
        throw std::invalid_argument(
            "inkling2 compact snapshot has no conv state");
      }
      ThrowOnHipError(
          hipMemcpyAsync(d_inkling_conv, payload.data() + sections.conv_offset,
                         sections.conv_bytes, hipMemcpyHostToDevice, stream),
          "failed to restore inkling2 compact snapshot conv state");
    }
    ThrowOnHipError(hipStreamSynchronize(stream),
                    "failed to synchronize inkling2 compact snapshot restore");
    return;
  }
  const auto layout = ParseCompactSnapshotLayout(payload);
  if (payload.size() >= kCompactSnapshotHeaderBytes &&
      GetLittleEndian<std::uint32_t>(payload, 8) == kGlimmerCompactVersion) {
    throw std::invalid_argument(
        "Glimmer compact snapshot does not belong to this arena");
  }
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
  window_rows_restored_at_ = expected_valid_context;
  // A compact copy describes the linear layout; the window layers of a mirrored
  // ring take the rows that are still read.
  const bool ring = flint_ring_half_ != 0U;
  if (layout.live_kv_bytes_per_plane != 0 && ring) {
    RestoreFlintRingRows(payload.data() + layout.k_offset,
                         payload.data() + layout.v_offset,
                         layout.valid_context);
  } else if (layout.live_kv_bytes_per_plane != 0) {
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
  if (ring) {
    if (d_glimmer_kv_f16 != nullptr) {
      CastFlintRingRows(layout.valid_context);
      glimmer_kv_f16_valid_rows_ = layout.valid_context;
    }
    if (d_flint_kv8_values != nullptr && d_flint_kv8_scales != nullptr)
      QuantFlintRingRows(layout.valid_context);
  } else if (d_glimmer_kv_f16 != nullptr && d_kv_cache != nullptr) {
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
  if (!ring && d_flint_kv8_values != nullptr && d_flint_kv8_scales != nullptr &&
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

void QwenGpuArena::InitCompactKvGeometry() {
  glimmer_layer_rows_.fill(0);
  glimmer_layer_base_.fill(0);
  compact_kv_plane_elements_ = 0;
  glimmer_stage_rows_ = 0;
  flint_ring_half_ = 0;
  // Flint mirrored ring: window layers hold 2R rows (R = window + largest
  // prompt chunk, rounded up), full layers stay linear at max_context.
  // The per-layer arrays double as the ring geometry so the plane size, the
  // layer pointers and the memory estimate agree.
  if (!config_.UsesCompactKvLayout()) {
    if (config_.flint && FlintMirroredRingEnabled()) {
      const std::uint32_t ring =
          config_.MirroredRingRows(max_context_, max_batch_);
      if (ring != 0U) {
        if (config_.num_layers > glimmer_layer_rows_.size()) {
          throw std::length_error(
              "flint ring layer count exceeds the geometry cap");
        }
        const std::size_t kv =
            static_cast<std::size_t>(config_.num_key_value_heads) *
            config_.head_dim;
        std::size_t base = 0;
        for (std::uint32_t layer = 0; layer < config_.num_layers; ++layer) {
          const std::uint32_t rows =
              config_.LayerSwaWindow(layer) != 0U ? 2U * ring : max_context_;
          glimmer_layer_rows_[layer] = rows;
          glimmer_layer_base_[layer] = base;
          base += static_cast<std::size_t>(rows) * kv;
        }
        compact_kv_plane_elements_ = base;
        flint_ring_half_ = ring;
      }
    }
    return;
  }
  if (config_.num_layers > glimmer_layer_rows_.size()) {
    throw std::length_error("compact KV layer count exceeds the geometry cap");
  }
  const std::size_t kv =
      static_cast<std::size_t>(config_.num_key_value_heads) * config_.head_dim;
  std::size_t base = 0;
  bool any_ring = false;
  for (std::uint32_t layer = 0; layer < config_.num_layers; ++layer) {
    const std::uint32_t rows = config_.LayerKvRows(layer, max_context_);
    glimmer_layer_rows_[layer] = rows;
    glimmer_layer_base_[layer] = base;
    base += static_cast<std::size_t>(rows) * kv;
    if (config_.LayerKvRing(layer, max_context_)) {
      any_ring = true;
    }
  }
  compact_kv_plane_elements_ = base;
  if (any_ring) {
    // The stage origin is aligned down to a 16-row key tile so the WMMA
    // window sweep keeps the full-cache tile phase; that can add up to 15
    // leading rows ahead of the window. Size for W - 1 + 15 + max_batch_.
    std::uint64_t cap =
        static_cast<std::uint64_t>(config_.swa_window) + max_batch_ + 15U;
    if (cap > max_context_) {
      cap = max_context_;
    }
    if (cap < 1U) {
      cap = 1U;
    }
    glimmer_stage_rows_ = static_cast<std::uint32_t>(cap);
  }
}

QwenGpuArena::QwenGpuArena(const core::ModelConfig& config,
                           std::uint32_t max_context,
                           QwenExecutionPolicy policy)
    : config_(config),
      max_context_(std::max(max_context, 1U)),
      max_batch_(PromptRows(config, max_context_, policy)),
      policy_(policy),
      incremental_snapshots_(CacheDeltaEnabled()),
      restore_skip_(CacheRestoreSkipEnabled()) {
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
      // S2 last-block counters, one buffer per session: a launch's last
      // finisher resets its kv head's counter, so the shared default would
      // let one session release another's combine early.
      HIP_CHECK(hipMalloc(
          &d_inkling_s2_done,
          models::inkling2::kInkling2DattnS2DoneCap * sizeof(std::uint32_t)));
      HIP_CHECK(hipMemsetAsync(
          d_inkling_s2_done, 0,
          models::inkling2::kInkling2DattnS2DoneCap * sizeof(std::uint32_t),
          stream));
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
    // Flint mirrored-ring slot words, staged beside the positions: one word
    // per pass row, same capacity as d_prompt_tokens. Other families leave it
    // null so their footprint is unchanged.
    if (config_.flint) {
      HIP_CHECK(hipMalloc(&d_flint_ring_slot, std::max<std::size_t>(batch, 2) *
                                                  sizeof(std::uint32_t)));
    }
    // The paired chooser captures the draft taps plus the final MTP row.
    // Match SetTargetLayerCapture and the arena memory estimate.
    HIP_CHECK(hipMalloc(&d_target_layer_features,
                        kMaxTargetLayerTaps * hidden_size * sizeof(float)));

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
    // Half-precision rows of a dense check; null keeps the short check.
    if (const std::size_t half_bytes = VerifyHalfBytes(config_);
        half_bytes != 0) {
      HIP_CHECK(hipMalloc(&d_verify_half, half_bytes));
    }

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
    // Muse Glimmer decodes and verifies through the same fp32 split-K
    // kernel when SUPERROC_GLIMMER_SPLITK=1; its verify rows keep up to
    // eight rows' partials at once too.
    if (config_.lfm2 || config_.flint || config_.llama ||
        config_.attention_only) {
      const std::size_t splits = (config_.flint || config_.attention_only)
                                     ? kFlintAttnPartialSplits
                                     : 128U;
      HIP_CHECK(
          hipMalloc(&d_lfm2_attn_partial,
                    static_cast<std::size_t>(config_.num_attention_heads) *
                        splits * (head_dim + 2) * sizeof(float)));
    }
    // Muse Glimmer split-K verify: one device position word per verify row,
    // copied once before the layer loop.
    if (config_.attention_only) {
      HIP_CHECK(hipMalloc(&d_glimmer_split_pos,
                          kGlimmerVerifyRows * sizeof(std::uint32_t)));
    }

    InitCompactKvGeometry();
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
      // The attention-only family shares these planes for its own switch
      // (SUPERROC_GLIMMER_KV8_FULL); its layer count is the full count, so
      // the dense scale indexing below is unchanged.
      if ((config_.flint && FlintKv8DecodeEnabled()) ||
          (config_.attention_only && GlimmerKv8FullEnabled())) {
        const std::size_t legacy_total =
            config_.attention_only ? GetLegacyAttentionKvPlaneElements()
                                   : total_kv;
        HIP_CHECK(hipMalloc(&d_flint_kv8_values, legacy_total * 2));
        // The scale plane holds one float per (layer, pos, kv head): with the
        // mirrored ring each window layer has 2R positions, like the values.
        std::size_t scales = 0;
        if (flint_ring_half_ != 0U) {
          for (std::uint32_t layer = 0; layer < config_.num_layers; ++layer) {
            scales = CheckedSum(scales,
                                CheckedMultiply(glimmer_layer_rows_[layer],
                                                config_.num_key_value_heads));
          }
        } else {
          scales = CheckedMultiply(
              CheckedMultiply(config_.FullAttentionLayerCount(), max_context_),
              config_.num_key_value_heads);
        }
        HIP_CHECK(hipMalloc(&d_flint_kv8_scales, scales * 2 * sizeof(float)));
      }
      if (config_.attention_only && glimmer_stage_rows_ != 0) {
        const std::size_t stage_plane =
            static_cast<std::size_t>(glimmer_stage_rows_) * kv_size;
        HIP_CHECK(hipMalloc(
            &d_glimmer_kv_stage,
            CheckedMultiply(stage_plane,
                            2U * sizeof(float) + 2U * sizeof(std::uint16_t))));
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
              .verify_half = {static_cast<std::uint16_t*>(d_verify_half),
                              d_verify_half == nullptr
                                  ? std::size_t{0}
                                  : kQwenDenseVerifyRows *
                                        VerifyHalfInputWidth(config_)},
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

bool QwenGpuArena::EnsureWmmaPackedWorkspace(std::uint32_t rows) {
  const std::size_t layers = config_.FullAttentionLayerCount();
  if (layers == 0 || config_.num_key_value_heads == 0) {
    return false;
  }
  const std::uint32_t aligned = (rows + 15u) & ~std::uint32_t{15};
  if (aligned <= wmma_packed_rows_) {
    return true;
  }
  const std::size_t plane_halves = CheckedMultiply(
      CheckedMultiply(config_.num_key_value_heads, aligned), config_.head_dim);
  const std::size_t bytes =
      CheckedMultiply(CheckedMultiply(plane_halves, std::size_t{2}), layers);
  // The prefill does without this workspace, but not without the buffers a
  // later step allocates: on a dedicated card those come first.
  if (RequiresLocalVram()) {
    const std::size_t shared = policy_.shared_prompt_bytes;
    const std::size_t held = ::KatMoeGroupedScratchHeldBytes() +
                             ::QwenMoeRoutedF16ScratchHeldBytes();
    const std::size_t later =
        (shared > held ? shared - held : 0) +
        EstimateLaterBytes(config_, max_context_, policy_, true, true);
    const std::size_t given_back = CheckedMultiply(
        CheckedMultiply(
            CheckedMultiply(config_.num_key_value_heads, wmma_packed_rows_),
            config_.head_dim),
        CheckedMultiply(std::size_t{4}, layers));
    std::size_t free = 0;
    std::size_t total = 0;
    if (hipMemGetInfo(&free, &total) == hipSuccess &&
        free + given_back < CheckedSum(CheckedMultiply(bytes, 2), later)) {
      return false;
    }
  }
  // Free first: a grow never needs both sizes resident, and on failure the
  // prefill falls back to the transient whole-prefix pack (capacity 0).
  if (d_wmma_packed_k != nullptr)
    LogCleanupError(hipFree(d_wmma_packed_k));
  if (d_wmma_packed_v != nullptr)
    LogCleanupError(hipFree(d_wmma_packed_v));
  d_wmma_packed_k = nullptr;
  d_wmma_packed_v = nullptr;
  wmma_packed_rows_ = 0;
  wmma_packed_through_.assign(layers, 0);
  void* k = nullptr;
  void* v = nullptr;
  hipError_t status = hipMalloc(&k, bytes);
  if (status == hipSuccess) {
    status = hipMalloc(&v, bytes);
    if (status != hipSuccess) {
      LogCleanupError(hipFree(k));
      k = nullptr;
    }
  }
  if (k == nullptr || v == nullptr) {
    std::fprintf(stderr,
                 "wmma packed workspace: %zu bytes per plane did not fit; "
                 "prefill keeps the per-chunk prefix pack\n",
                 bytes);
    return false;
  }
  d_wmma_packed_k = k;
  d_wmma_packed_v = v;
  wmma_packed_rows_ = aligned;
  return true;
}

std::span<float> QwenGpuArena::WmmaPackedK(
    std::uint32_t attn_layer) const noexcept {
  if (d_wmma_packed_k == nullptr) {
    return {};
  }
  const std::size_t floats =
      (static_cast<std::size_t>(config_.num_key_value_heads) *
       wmma_packed_rows_ * config_.head_dim) /
      2;
  return {reinterpret_cast<float*>(d_wmma_packed_k) +
              static_cast<std::size_t>(attn_layer) * floats,
          floats};
}

std::span<float> QwenGpuArena::WmmaPackedV(
    std::uint32_t attn_layer) const noexcept {
  if (d_wmma_packed_v == nullptr) {
    return {};
  }
  const std::size_t floats =
      (static_cast<std::size_t>(config_.num_key_value_heads) *
       wmma_packed_rows_ * config_.head_dim) /
      2;
  return {reinterpret_cast<float*>(d_wmma_packed_v) +
              static_cast<std::size_t>(attn_layer) * floats,
          floats};
}

std::uint32_t* QwenGpuArena::WmmaPackedThrough(std::uint32_t attn_layer) {
  if (attn_layer >= wmma_packed_through_.size()) {
    return nullptr;
  }
  return &wmma_packed_through_[attn_layer];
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
      glimmer_layer_rows_(other.glimmer_layer_rows_),
      glimmer_layer_base_(other.glimmer_layer_base_),
      compact_kv_plane_elements_(other.compact_kv_plane_elements_),
      flint_ring_half_(other.flint_ring_half_),
      inkling_kv_(other.inkling_kv_),
      inkling_window_(other.inkling_window_),
      target_layer_ids_(std::move(other.target_layer_ids_)),
      incremental_snapshots_(other.incremental_snapshots_),
      restore_skip_(other.restore_skip_),
      kv_lineage_(std::move(other.kv_lineage_)),
      kv_lineage_rows_(std::exchange(other.kv_lineage_rows_, 0)),
      window_rows_restored_at_(
          std::exchange(other.window_rows_restored_at_, 0)),
      wmma_packed_rows_(std::exchange(other.wmma_packed_rows_, 0)),
      wmma_packed_through_(std::move(other.wmma_packed_through_)) {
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
  d_wmma_packed_k = other.d_wmma_packed_k;
  d_wmma_packed_v = other.d_wmma_packed_v;
  d_kv_cache = other.d_kv_cache;
  d_glimmer_kv_f16 = other.d_glimmer_kv_f16;
  d_flint_kv8_values = other.d_flint_kv8_values;  // K2 int8
  d_flint_kv8_scales = other.d_flint_kv8_scales;  // K2 int8
  d_ssm_conv_state = other.d_ssm_conv_state;
  d_ssm_deltanet_state = other.d_ssm_deltanet_state;
  d_prompt_tokens = other.d_prompt_tokens;
  d_flint_ring_slot = other.d_flint_ring_slot;
  d_target_layer_features = other.d_target_layer_features;
  stream = other.stream;
  hipblas_handle = other.hipblas_handle;
  hipblaslt_gemm = std::move(other.hipblaslt_gemm);
  d_scratch_bf16 = other.d_scratch_bf16;
  d_scratch_q8_act = other.d_scratch_q8_act;
  d_split_k_attention = other.d_split_k_attention;
  d_weights_bf16 = other.d_weights_bf16;
  d_verify_half = other.d_verify_half;
  d_moe_logits = other.d_moe_logits;
  d_lfm2_attn_partial = other.d_lfm2_attn_partial;
  d_glimmer_split_pos = other.d_glimmer_split_pos;
  d_glimmer_kv_stage = other.d_glimmer_kv_stage;
  glimmer_stage_rows_ = other.glimmer_stage_rows_;
  d_flint_router_f16 = other.d_flint_router_f16;
  d_flint_f16_scratch = other.d_flint_f16_scratch;
  flint_f16_scratch_elems = other.flint_f16_scratch_elems;
  flint_cast_src = other.flint_cast_src;
  flint_cast_batch = other.flint_cast_batch;
  flint_cast_elems = other.flint_cast_elems;
  flint_cast_valid = other.flint_cast_valid;
  flint_side_stream = other.flint_side_stream;
  for (int i = 0; i < 2; ++i)
    flint_side_event[i] = other.flint_side_event[i];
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
  d_inkling_s2_done = other.d_inkling_s2_done;
  d_inkling_kv8 = other.d_inkling_kv8;
  d_inkling_kv8_scales = other.d_inkling_kv8_scales;
  inkling_kv8_rows = other.inkling_kv8_rows;
  stock_experts = std::move(other.stock_experts);
  stock_experts_ready = other.stock_experts_ready;
  d_ssm_conv_buffers_ = other.d_ssm_conv_buffers_;
  d_ssm_deltanet_buffers_ = other.d_ssm_deltanet_buffers_;
  live_recurrent_ = other.live_recurrent_;
  saved_recurrent_ = other.saved_recurrent_;
  source_recurrent_ = other.source_recurrent_;
  recurrent_log_ = std::exchange(other.recurrent_log_, {});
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
  other.d_wmma_packed_k = nullptr;
  other.d_wmma_packed_v = nullptr;
  other.d_kv_cache = nullptr;
  other.d_glimmer_kv_f16 = nullptr;
  other.d_flint_kv8_values = nullptr;  // K2 int8
  other.d_flint_kv8_scales = nullptr;  // K2 int8
  other.d_ssm_conv_state = nullptr;
  other.d_ssm_deltanet_state = nullptr;
  other.d_prompt_tokens = nullptr;
  other.d_flint_ring_slot = nullptr;
  other.d_target_layer_features = nullptr;
  other.stream = nullptr;
  other.hipblas_handle = nullptr;
  other.d_scratch_bf16 = nullptr;
  other.d_scratch_q8_act = nullptr;
  other.d_split_k_attention = nullptr;
  other.d_weights_bf16 = nullptr;
  other.d_verify_half = nullptr;
  other.d_moe_logits = nullptr;
  other.d_lfm2_attn_partial = nullptr;
  other.d_glimmer_split_pos = nullptr;
  other.d_glimmer_kv_stage = nullptr;
  other.glimmer_stage_rows_ = 0;
  other.d_flint_router_f16 = nullptr;
  other.d_flint_f16_scratch = nullptr;
  other.flint_f16_scratch_elems = 0;
  other.flint_cast_src = nullptr;
  other.flint_cast_batch = 0;
  other.flint_cast_elems = 0;
  other.flint_cast_valid = false;
  other.flint_side_stream = nullptr;
  for (int i = 0; i < 2; ++i)
    other.flint_side_event[i] = nullptr;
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
  other.d_inkling_s2_done = nullptr;
  other.d_inkling_kv8 = nullptr;
  other.d_inkling_kv8_scales = nullptr;
  other.inkling_kv8_rows.fill(0);
  other.stock_experts = quant::StockExpertsHandle{};
  other.stock_experts_ready = false;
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
    glimmer_layer_rows_ = other.glimmer_layer_rows_;
    glimmer_layer_base_ = other.glimmer_layer_base_;
    compact_kv_plane_elements_ = other.compact_kv_plane_elements_;
    flint_ring_half_ = other.flint_ring_half_;
    inkling_kv_ = other.inkling_kv_;
    inkling_window_ = other.inkling_window_;
    target_layer_ids_ = std::move(other.target_layer_ids_);
    incremental_snapshots_ = other.incremental_snapshots_;
    restore_skip_ = other.restore_skip_;
    kv_lineage_ = std::move(other.kv_lineage_);
    kv_lineage_rows_ = std::exchange(other.kv_lineage_rows_, 0);
    window_rows_restored_at_ = std::exchange(other.window_rows_restored_at_, 0);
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
    d_flint_ring_slot = other.d_flint_ring_slot;
    d_target_layer_features = other.d_target_layer_features;
    stream = other.stream;
    hipblas_handle = other.hipblas_handle;
    hipblaslt_gemm = std::move(other.hipblaslt_gemm);
    d_scratch_bf16 = other.d_scratch_bf16;
    d_scratch_q8_act = other.d_scratch_q8_act;
    d_split_k_attention = other.d_split_k_attention;
    d_weights_bf16 = other.d_weights_bf16;
    d_verify_half = other.d_verify_half;
    d_moe_logits = other.d_moe_logits;
    d_lfm2_attn_partial = other.d_lfm2_attn_partial;
    d_glimmer_split_pos = other.d_glimmer_split_pos;
    d_glimmer_kv_stage = other.d_glimmer_kv_stage;
    glimmer_stage_rows_ = other.glimmer_stage_rows_;
    d_flint_router_f16 = other.d_flint_router_f16;
    d_flint_f16_scratch = other.d_flint_f16_scratch;
    flint_f16_scratch_elems = other.flint_f16_scratch_elems;
    flint_cast_src = other.flint_cast_src;
    flint_cast_batch = other.flint_cast_batch;
    flint_cast_elems = other.flint_cast_elems;
    flint_cast_valid = other.flint_cast_valid;
    flint_side_stream = other.flint_side_stream;
    for (int i = 0; i < 2; ++i)
      flint_side_event[i] = other.flint_side_event[i];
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
    d_inkling_s2_done = other.d_inkling_s2_done;
    d_inkling_kv8 = other.d_inkling_kv8;
    d_inkling_kv8_scales = other.d_inkling_kv8_scales;
    inkling_kv8_rows = other.inkling_kv8_rows;
    stock_experts = std::move(other.stock_experts);
    stock_experts_ready = other.stock_experts_ready;
    d_ssm_conv_buffers_ = other.d_ssm_conv_buffers_;
    d_ssm_deltanet_buffers_ = other.d_ssm_deltanet_buffers_;
    live_recurrent_ = other.live_recurrent_;
    saved_recurrent_ = other.saved_recurrent_;
    source_recurrent_ = other.source_recurrent_;
    recurrent_log_ = std::exchange(other.recurrent_log_, {});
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
    other.d_flint_ring_slot = nullptr;
    other.d_target_layer_features = nullptr;
    other.stream = nullptr;
    other.hipblas_handle = nullptr;
    other.d_scratch_bf16 = nullptr;
    other.d_scratch_q8_act = nullptr;
    other.d_split_k_attention = nullptr;
    other.d_weights_bf16 = nullptr;
    other.d_verify_half = nullptr;
    other.d_moe_logits = nullptr;
    other.d_lfm2_attn_partial = nullptr;
    other.d_glimmer_split_pos = nullptr;
    other.d_glimmer_kv_stage = nullptr;
    other.glimmer_stage_rows_ = 0;
    other.d_flint_router_f16 = nullptr;
    other.d_flint_f16_scratch = nullptr;
    other.flint_f16_scratch_elems = 0;
    other.flint_cast_src = nullptr;
    other.flint_cast_batch = 0;
    other.flint_cast_elems = 0;
    other.flint_cast_valid = false;
    other.flint_side_stream = nullptr;
    for (int i = 0; i < 2; ++i)
      other.flint_side_event[i] = nullptr;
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
    other.d_inkling_s2_done = nullptr;
    other.d_inkling_kv8 = nullptr;
    other.d_inkling_kv8_scales = nullptr;
    other.inkling_kv8_rows.fill(0);
    other.stock_experts = quant::StockExpertsHandle{};
    other.stock_experts_ready = false;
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
  // A reset state is rewritten from position 0.
  SetSnapshotLineage({}, 0);
  window_rows_restored_at_ = 0;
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
  recurrent_log_.at = {};
  recurrent_log_.begin = recurrent_log_.end = 0;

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
  // The persistent WMMA packed-KV workspace dies with the sequence; the next
  // prompt sizes it from its own end position again.
  if (d_wmma_packed_k != nullptr)
    LogCleanupError(hipFree(d_wmma_packed_k));
  if (d_wmma_packed_v != nullptr)
    LogCleanupError(hipFree(d_wmma_packed_v));
  d_wmma_packed_k = nullptr;
  d_wmma_packed_v = nullptr;
  wmma_packed_rows_ = 0;
  wmma_packed_through_.clear();
  if (d_inkling_s2_done != nullptr) {
    // A new sequence starts with every S2 last-block counter at zero.
    HIP_CHECK(hipMemsetAsync(
        d_inkling_s2_done, 0,
        models::inkling2::kInkling2DattnS2DoneCap * sizeof(std::uint32_t),
        stream));
  }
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
  if (d_wmma_packed_k != nullptr)
    LogCleanupError(hipFree(d_wmma_packed_k));
  if (d_wmma_packed_v != nullptr)
    LogCleanupError(hipFree(d_wmma_packed_v));
  wmma_packed_rows_ = 0;
  wmma_packed_through_.clear();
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
  if (d_inkling_s2_done != nullptr)
    LogCleanupError(hipFree(d_inkling_s2_done));
  if (d_inkling_kv8 != nullptr)
    LogCleanupError(hipFree(d_inkling_kv8));
  if (d_inkling_kv8_scales != nullptr)
    LogCleanupError(hipFree(d_inkling_kv8_scales));
  quant::StockExpertsDestroy(&stock_experts);
  stock_experts_ready = false;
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
  if (d_flint_ring_slot != nullptr)
    LogCleanupError(hipFree(d_flint_ring_slot));
  if (d_scratch_bf16 != nullptr)
    LogCleanupError(hipFree(d_scratch_bf16));
  if (d_scratch_q8_act != nullptr)
    LogCleanupError(hipFree(d_scratch_q8_act));
  if (d_split_k_attention != nullptr)
    LogCleanupError(hipFree(d_split_k_attention));
  if (d_weights_bf16 != nullptr)
    LogCleanupError(hipFree(d_weights_bf16));
  if (d_verify_half != nullptr)
    LogCleanupError(hipFree(d_verify_half));
  LogCleanupError(hipFree(d_moe_logits));
  LogCleanupError(hipFree(d_lfm2_attn_partial));
  if (d_glimmer_split_pos != nullptr)
    LogCleanupError(hipFree(d_glimmer_split_pos));
  if (d_glimmer_kv_stage != nullptr)
    LogCleanupError(hipFree(d_glimmer_kv_stage));
  d_glimmer_kv_stage = nullptr;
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
  if (d_flint_check != nullptr)
    LogCleanupError(hipFree(d_flint_check));
  for (int i = 0; i < 2; ++i) {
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
  d_inkling_s2_done = nullptr;
  d_flint_kv8_values = nullptr;  // K2 int8
  d_flint_kv8_scales = nullptr;  // K2 int8
  d_ssm_conv_state = nullptr;
  d_ssm_deltanet_state = nullptr;
  d_prompt_tokens = nullptr;
  d_flint_ring_slot = nullptr;
  d_scratch_bf16 = nullptr;
  d_scratch_q8_act = nullptr;
  d_split_k_attention = nullptr;
  d_weights_bf16 = nullptr;
  d_verify_half = nullptr;
  d_flint_f16_scratch = nullptr;
  flint_f16_scratch_elems = 0;
  flint_cast_src = nullptr;
  flint_cast_batch = 0;
  flint_cast_elems = 0;
  flint_cast_valid = false;
  flint_side_stream = nullptr;
  for (int i = 0; i < 2; ++i)
    flint_side_event[i] = nullptr;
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
