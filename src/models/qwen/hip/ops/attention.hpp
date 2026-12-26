#ifndef SUPERROC_MODELS_QWEN_HIP_OPS_ATTENTION_HPP_
#define SUPERROC_MODELS_QWEN_HIP_OPS_ATTENTION_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/execution_policy.hpp"
#include "src/models/qwen/vision/rope.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

namespace superroc::hip {

/// Computes Fused QKV Projections for Full Attention layers in a single kernel
void LaunchFusedQKVProjections(const void* q_w, core::GgmlType q_type,
                               const void* k_w, core::GgmlType k_type,
                               const void* v_w, core::GgmlType v_type,
                               const float* x, float* q_out, float* k_out,
                               float* v_out, std::size_t q_dim,
                               std::size_t kv_dim, std::size_t hidden_size,
                               hipStream_t stream = nullptr,
                               bool prepared = false);

/// Computes Grouped-Query Softmax Attention with KV-cache and optional gating
/// on GPU. Production supplies canonical FP16 K/V; the independent validation
/// fallback supplies FP32 K/V. Tests may supply both representations. When
/// skip_kv_write is true the selected KV cache is assumed already written
/// (e.g. by the fused QK norm+RoPE kernel, opt-c010-qk-rope-kv).
void LaunchAttention(const float* q, const float* k, const float* v,
                     const float* gate, float* k_cache, float* v_cache,
                     void* k_cache_f16, void* v_cache_f16, float* out_context,
                     std::uint32_t layer_idx, std::uint32_t pos,
                     std::uint32_t max_context, std::uint32_t num_heads,
                     std::uint32_t num_kv_heads, std::uint32_t head_dim,
                     hipStream_t stream = nullptr,
                     float* split_k_scratch = nullptr,
                     bool skip_kv_write = false, void* k_cache_i8 = nullptr,
                     void* v_cache_i8 = nullptr, void* k_scale_f16 = nullptr,
                     void* v_scale_f16 = nullptr);

/// Runs consecutive verification queries with scalar decode arithmetic.
/// The selected KV cache must already contain all rows. Each row sees only
/// its causal prefix. Scratch for batch_size rows batches split-K too; a
/// smaller span retains the scalar split-K fallback.
void LaunchCausalDecodeAttention(
    const float* q, const float* gate, float* k_cache, float* v_cache,
    void* k_cache_f16, void* v_cache_f16, float* out_context,
    std::uint32_t layer_idx, std::uint32_t start_pos, std::size_t batch_size,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    hipStream_t stream = nullptr, std::span<float> split_k_scratch = {},
    void* k_cache_i8 = nullptr, void* v_cache_i8 = nullptr,
    void* k_scale_f16 = nullptr, void* v_scale_f16 = nullptr);

/// Computes Grouped-Query Softmax Attention reading position from device memory
void LaunchAttention(const float* q, const float* k, const float* v,
                     const float* gate, float* k_cache, float* v_cache,
                     void* k_cache_f16, void* v_cache_f16, float* out_context,
                     std::uint32_t layer_idx, const std::uint32_t* d_pos,
                     std::uint32_t max_context, std::uint32_t num_heads,
                     std::uint32_t num_kv_heads, std::uint32_t head_dim,
                     hipStream_t stream = nullptr, bool skip_kv_write = false,
                     void* k_cache_i8 = nullptr, void* v_cache_i8 = nullptr,
                     void* k_scale_f16 = nullptr, void* v_scale_f16 = nullptr);

/// Fuses per-head Q/K RMSNorm, RoPE, and the KV-cache write for a single decode
/// token into one launch (opt-c010-qk-rope-kv). Writes the normed+roped Q into
/// q_out and the normed+roped K into k_out, and K/V into every non-null cache
/// representation supplied by the caller. When the int8 planes (plus fp16
/// scales) are given, the kernels store Q8_0 blocks instead of f16 (one wave
/// per block of 32).
void LaunchFusedQKNormRoPEKvWrite(
    const float* q, const float* k, const float* v, const float* q_weight,
    const float* k_weight, float* q_out, float* k_out, float* k_cache,
    float* v_cache, void* k_cache_f16, void* v_cache_f16,
    std::uint32_t layer_idx, const std::uint32_t* d_pos,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps = 1e-6F,
    hipStream_t stream = nullptr,
    const models::qwen::vision::DeviceRope* rope = nullptr,
    void* k_cache_i8 = nullptr, void* v_cache_i8 = nullptr,
    void* k_scale_f16 = nullptr, void* v_scale_f16 = nullptr);

/// Batched Causal Attention for B tokens with KV Cache. When skip_kv_write is
/// true the KV cache is assumed already written by the fused prefill kernel
/// (opt-c010-qk-rope-kv). When out_context_bf16 is non-null the context is also
/// written as BF16, which saves the caller a conversion launch when the next
/// projection consumes BF16.
void LaunchBatchedAttention(const float* q, const float* k, const float* v,
                            const float* gate, float* k_cache, float* v_cache,
                            void* k_cache_f16, void* v_cache_f16,
                            float* out_context, std::uint32_t layer_idx,
                            std::uint32_t start_pos, std::size_t batch_size,
                            std::uint32_t max_context, std::uint32_t num_heads,
                            std::uint32_t num_kv_heads, std::uint32_t head_dim,
                            hipStream_t stream = nullptr,
                            bool skip_kv_write = false,
                            void* out_context_bf16 = nullptr);

/// Batched fuse of per-head Q/K RMSNorm, RoPE, and the KV-cache write across B
/// tokens into one launch (opt-c010-qk-rope-kv). Writes the normed+roped Q into
/// q_out and the normed+roped K into k_out, and K/V into every non-null cache
/// representation supplied by the caller. When the int8 planes (plus fp16
/// scales) are given, the kernels store Q8_0 blocks instead of f16 (one wave
/// per block of 32).
void LaunchBatchedFusedQKNormRoPEKvWrite(
    const float* q, const float* k, const float* v, const float* q_weight,
    const float* k_weight, float* q_out, float* k_out, float* k_cache,
    float* v_cache, void* k_cache_f16, void* v_cache_f16,
    std::uint32_t layer_idx, std::uint32_t start_pos, std::size_t batch_size,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps = 1e-6F,
    hipStream_t stream = nullptr,
    const models::qwen::vision::DeviceRope* rope = nullptr,
    void* k_cache_i8 = nullptr, void* v_cache_i8 = nullptr,
    void* k_scale_f16 = nullptr, void* v_scale_f16 = nullptr);

// every non-fused writer and every reader outside W1/W2
// refuses int8 arenas loudly at first use (K2-K4 implement the int8 arms).
inline void ThrowIfKv8PathUnsupported(QwenKvCacheStorage storage,
                                      const char* path) {
  if (storage == QwenKvCacheStorage::kInt8) {
    throw std::logic_error(std::string("kv8: ") + path +
                           " for int8 KV is not implemented in K1");
  }
}

/// Qwen3.8-specific causal GQA tile for gfx1151. The kernel processes 16 query
/// positions and two query heads per block while reusing one FP16 K/V tile.
/// Returns false for unsupported model shapes.
/// `lse_out`, when non-null, makes this one half of a split attention: the
/// kernel starts at `key_begin`, writes the partial log-sum-exp per
/// [head, token], and leaves the SiLU gate to the merge step. `skip_kv_write`
/// suppresses the KV-cache pack/sync when another half already did it.
[[nodiscard]] bool LaunchBatchedAttentionTile(
    const float* q, const float* k, const float* v, const float* gate,
    float* k_cache, float* v_cache, void* k_cache_f16, void* v_cache_f16,
    float* out_context, std::uint32_t layer_idx, std::uint32_t start_pos,
    std::size_t batch_size, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    hipStream_t stream = nullptr, float* lse_out = nullptr,
    std::uint32_t key_begin = 0, bool skip_kv_write = false);

/// Pack RoPE'd K/V into the F32 cache and the F16 tile cache. Same layout as
/// LaunchBatchedAttentionTile's pack, without running attention.
/// `sync_prefix` reconverts F32 rows [0, start_pos) into the F16 cache.
[[nodiscard]] bool LaunchPackTiledAttentionKv(
    const float* k, const float* v, float* k_cache, float* v_cache,
    void* k_cache_f16, void* v_cache_f16, std::uint32_t layer_idx,
    std::uint32_t start_pos, std::size_t batch_size, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    hipStream_t stream = nullptr, bool sync_prefix = true);

/// Masked prefill attention on the WMMA matrix cores.
/// Same contract as LaunchBatchedAttentionTile: it
/// packs the FP16 K/V cache unless `skip_kv_write`, masks keys in
/// [`key_begin`, min(context_end, query position]), and emits the partial
/// log-sum-exp into `lse_out` (suppressing the gate) when that is non-null.
/// Optional workspace spans hold temporary KV layouts and must not alias live
/// inputs, outputs or each other. Heads reuse the workspace in bounded groups
/// when the full layout does not fit. Persistent KV storage is unchanged.
/// When the int8 planes are given, K/V dequantize from Q8_0 on load; the
/// packed multi-head path is skipped and the tiled pack has no int8 arm, so
/// `skip_kv_write` must be true (the fused writer stored the chunk).
/// Returns false when the shape is unsupported, so the caller can fall back.
/// Window is the sliding-window size (0 = full attention). Only the
/// Glimmer (32,2,128) instantiation reads it; the (24,4)/(16,2) arms ignore
/// it.
/// Persistent packed workspace: when packed_capacity is nonzero, the workspace
/// spans are a per-layer buffer with one fixed per-head row capacity
/// (packed_capacity rows per KV head, K rows then 16-padded V rows), and the
/// prefix rows [0, *packed_through) are already packed from earlier chunks of
/// the same prompt (the KV cache rows they mirror are immutable). The launcher
/// then packs only the rows [start_pos, start_pos + batch_size) and advances
/// *packed_through on success; when *packed_through does not match start_pos
/// it packs the whole visible prefix once, as the transient path does per
/// call. The f16/int8 cache planes must start at row 0 of the layer for the
/// persistent mode (the transient mode reads them however they are offset).
/// packed_capacity 0 (or a workspace that cannot hold every head at that
/// capacity) keeps today's transient whole-prefix pack.
[[nodiscard]] bool LaunchQwenWmmaAttention(
    const float* q, const float* k, const float* v, const float* gate,
    float* k_cache, float* v_cache, void* k_cache_f16, void* v_cache_f16,
    float* out_context, std::uint32_t layer_idx, std::uint32_t start_pos,
    std::size_t batch_size, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    hipStream_t stream = nullptr, float* lse_out = nullptr,
    std::uint32_t key_begin = 0, bool skip_kv_write = false,
    std::span<float> packed_k_workspace = {},
    std::span<float> packed_v_workspace = {}, std::uint32_t window = 0,
    const float* sinks = nullptr, std::uint32_t key_limit = 0,
    void* k_cache_i8 = nullptr, void* v_cache_i8 = nullptr,
    void* k_scale_f16 = nullptr, void* v_scale_f16 = nullptr,
    bool single_sweep = false, std::uint32_t packed_capacity = 0,
    std::uint32_t* packed_through = nullptr);

/// On unless SUPERROC_ATTN_FOLDED=0 (read once).
[[nodiscard]] bool FoldedDecodeAttentionOn();

/// Decode or verification attention for rows at start_pos.. on the matrix unit
/// (heads 24/4, 16/2, 16/4 and 32/2 at head dim 256, FP16 KV, from 1024 keys
/// on): the blocks of a KV head take the key tiles in turn and fold the group's
/// query heads into rows; the split merge applies the gate. The cache already
/// holds the rows' keys and values.
/// When the int8 planes are given, K/V dequantize from Q8_0 on load (27B 24/4
/// shape only; other shapes fail closed by returning false). Returns false when
/// the shape or scratch does not fit.
[[nodiscard]] bool LaunchQwenFoldedDecodeAttention(
    const float* q, const float* gate, void* k_cache_f16, void* v_cache_f16,
    float* out_context, std::uint32_t layer_idx, std::uint32_t start_pos,
    std::size_t rows, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, hipStream_t stream,
    std::span<float> scratch, void* k_cache_i8 = nullptr,
    void* v_cache_i8 = nullptr, void* k_scale_f16 = nullptr,
    void* v_scale_f16 = nullptr);

/// Large-batch causal attention using float32 QK/PV GEMMs and one reusable
/// [batch, context] score buffer.
void LaunchBatchedAttentionGemm(
    hipblasHandle_t handle, const float* q, const float* k, const float* v,
    const float* gate, float* k_cache, float* v_cache, void* k_cache_f16,
    void* v_cache_f16, float* scores, float* out_context,
    std::uint32_t layer_idx, std::uint32_t start_pos, std::size_t batch_size,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    hipStream_t stream = nullptr);

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_QWEN_HIP_OPS_ATTENTION_HPP_
