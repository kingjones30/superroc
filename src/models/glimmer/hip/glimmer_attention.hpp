#ifndef SUPERROC_MODELS_GLIMMER_HIP_GLIMMER_ATTENTION_HPP_
#define SUPERROC_MODELS_GLIMMER_HIP_GLIMMER_ATTENTION_HPP_

#include <cstddef>
#include <cstdint>
#include <span>

#include "src/models/glimmer/hip/glimmer_decode.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace superroc::hip {

// The fp16 KV plane layout. The fp32 cache stays head-major
// ((layer*nkv+kv)*maxctx+pos)*hd+d (decode and the reference read it). The
// fp16 plane is TOKEN-major ((layer*maxctx+pos)*nkv+kv)*hd+d, K then V, so
// the WMMA canonical and packed paths read it directly. Same element count;
// only the index changes.
/// GLIMMER_ATTN=0 keeps the fp32 reference path. Unset or 1 uses the
/// WMMA kernel first, then the shared kernel. Fixed for the process.
[[nodiscard]] bool GlimmerSharedAttnOn() noexcept;

/// Cast the fp32 KV reference rows [0, valid_rows) into the token-major
/// fp16 plane. Used after a snapshot restore, which writes only the fp32
/// plane. Rows past valid_rows are stale in both planes until a dual-write
/// overwrites them.
/// `layer_base` casts a single layer of a many-layer plane, and
/// `plane_layers` says how many layers the WHOLE plane holds -- the K/V half
/// stride is the full per-half plane, not the block being cast, because V
/// always starts one whole K plane past K. Passing 0 for `plane_layers` keeps
/// The original behaviour (stride = `layers`), so arena.cpp's two
/// snapshot-restore calls, which pass neither, are byte-for-byte unchanged.
/// ring_rows mirrors each converted row (see the Range form), plane_stride
/// overrides the half stride like it.
[[nodiscard]] GlimmerLaunchStatus LaunchGlimmerCastKvFp16(
    const float* src, void* dst, std::uint32_t layers,
    std::uint32_t max_context, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, std::uint32_t valid_rows, hipStream_t stream,
    std::uint32_t layer_base = 0, std::uint32_t plane_layers = 0,
    std::uint32_t ring_rows = 0, std::size_t plane_stride = 0);

/// Same remap, restricted to the row range [row_begin, valid_rows): callers
/// that keep an fp16 mirror of the fp32 cache convert only the rows written
/// since their previous cast. ring_rows (the mirrored Flint ring half R,
/// 0 = no mirror) stores each converted row at its mirror too; ringed Flint
/// callers pass the layer's own base pointers with max_context 2R.
/// `mirror_from` (default 0 = every row) mirrors only rows at or past it;
/// Flint prompt callers pass their last window + 64 rows' slot.
/// plane_stride overrides the K/V half stride (0 = layers * max_context rows
/// as today); ringed callers pass the whole ringed half plane.
[[nodiscard]] GlimmerLaunchStatus LaunchGlimmerCastKvFp16Range(
    const float* src, void* dst, std::uint32_t layers,
    std::uint32_t max_context, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, std::uint32_t row_begin, std::uint32_t valid_rows,
    hipStream_t stream, std::uint32_t layer_base = 0,
    std::uint32_t plane_layers = 0, std::uint32_t ring_rows = 0,
    std::size_t plane_stride = 0, std::uint32_t mirror_from = 0);

/// GLIMMER compact KV cast: fp32 head-major layer slice -> token-major fp16
/// layer slice for one layer. `src` and `dst` point at the layer's K plane
/// start; the V plane starts `plane_stride` elements past each pointer.
/// Positions in [row_begin, valid_rows) map to slot = pos % ring_rows when
/// ring_rows != 0, else slot = pos; `rows` is the layer's slot capacity.
[[nodiscard]] GlimmerLaunchStatus LaunchGlimmerCastKvRing(
    const float* src, void* dst, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, std::uint32_t rows, std::size_t plane_stride,
    std::uint32_t row_begin, std::uint32_t valid_rows, std::uint32_t ring_rows,
    hipStream_t stream);

/// GLIMMER ring commit after a staged sliding-window prefill chunk: copy the
/// last `count` new rows from the stage's head-major fp32 planes into the
/// ring's fp32 slots and simultaneously convert them into the ring's
/// token-major fp16 plane. `stage_f32`/`ring_f32`/`ring_f16` point at K.
[[nodiscard]] GlimmerLaunchStatus LaunchGlimmerCommitKvRing(
    const float* stage_f32, float* ring_f32, void* ring_f16,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t stage_rows, std::uint32_t ring_rows,
    std::size_t stage_plane_elements, std::size_t ring_plane_elements,
    std::uint32_t start_pos, std::uint32_t count, std::uint32_t stage_row_begin,
    hipStream_t stream);

/// GLIMMER ring rollback for speculative verification. One descriptor per
/// sliding-window layer (device pointers to the layer's fp32 head-major and
/// fp16 token-major K/V ring slots and to its token-major backup); one
/// batched launch copies the slots for positions [start_pos, start_pos+rows)
/// of every layer into the backup rows [backup_row_offset, ...), or restores
/// them, instead of one launch per layer.
struct GlimmerRingBackupLayer {
  void* ring_k_f32;
  void* ring_v_f32;
  void* ring_k_f16;
  void* ring_v_f16;
  void* backup_k_f32;
  void* backup_v_f32;
  void* backup_k_f16;
  void* backup_v_f16;
  std::uint32_t ring_rows;
  std::uint32_t reserved;
};

[[nodiscard]] GlimmerLaunchStatus LaunchGlimmerRingBackupSave(
    const GlimmerRingBackupLayer* d_layers, std::uint32_t num_layers,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t start_pos,
    std::uint32_t rows, std::uint32_t backup_row_offset, hipStream_t stream);

[[nodiscard]] GlimmerLaunchStatus LaunchGlimmerRingBackupRestore(
    const GlimmerRingBackupLayer* d_layers, std::uint32_t num_layers,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t start_pos,
    std::uint32_t rows, std::uint32_t backup_row_offset, hipStream_t stream);

/// GQA-shared windowed attention over the token-major fp16 plane. One
/// block owns one KV head and up to 4 query rows, reads each fp16 K/V row
/// once, and serves all 16 query heads of that KV head. Q stays fp32.
/// fp32 accumulate, online softmax. Window 0 is full attention. Refuses any
/// shape other than head_dim 128 and 16 query heads per KV head, before
/// launch. This is the fallback when the WMMA path refuses a shape.
[[nodiscard]] GlimmerLaunchStatus LaunchGlimmerSharedAttention(
    const float* q, const float* gate, const void* k_f16, const void* v_f16,
    float* out, std::uint32_t layer, std::uint32_t start_pos,
    std::uint32_t batch, std::uint32_t window, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::size_t q_elems, std::size_t gate_elems, std::size_t cache_elems,
    std::size_t out_elems, hipStream_t stream);

/// WMMA matrix-core prefill attention over the token-major fp16 plane.
/// The KV cache is assumed already written (the prefill dual-write did it).
/// Window 0 selects the full-attention instantiation, nonzero the windowed
/// one. Returns ok=false (before any launch) when the shape is unsupported
/// so the caller can fall back. The packed workspaces are the arena's idle
/// FFN scratch; they must not alias live inputs, outputs or each other.
[[nodiscard]] GlimmerLaunchStatus LaunchGlimmerWmmaPrefillAttention(
    const float* q, const float* gate, const void* k_f16, const void* v_f16,
    float* out, std::uint32_t layer, std::uint32_t start_pos,
    std::uint32_t batch, std::uint32_t window, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::size_t q_elems, std::size_t gate_elems, std::size_t cache_elems,
    std::size_t out_elems, std::span<float> packed_k_workspace,
    std::span<float> packed_v_workspace, hipStream_t stream);

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_GLIMMER_HIP_GLIMMER_ATTENTION_HPP_
