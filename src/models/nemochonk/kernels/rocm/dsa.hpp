#ifndef SUPERROC_MODELS_NEMOCHONK_KERNELS_ROCM_DSA_HPP_
#define SUPERROC_MODELS_NEMOCHONK_KERNELS_ROCM_DSA_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

/// Sparse-attention layer kernels: multi-query attention over one KV head,
/// the indexer key cache and the indexer top-k list.
///
/// Attention: 16 query heads of 256 over one KV head of 256, causal, scale
/// 1/16, no RoPE or q/k norm. The KV cache holds f16 rows in position order:
/// row j is k/v of position j. A call covers `tokens` consecutive positions
/// starting at `start_pos`; token t sits at position `start_pos + t` and may
/// attend positions 0..position.
///
/// The caller appends the new rows with DsaKvAppend before the attention
/// call, because all 16 query heads read every new row (including their own).
///
/// A query may instead attend only the keys in a per-query index list (the
/// indexer's top-k). Entries above the query's own position are still masked
/// out, so a list that carries future positions is safe.
///
/// The indexer keeps, per cached token, a LayerNorm'd 128-dimensional key:
///   kI[t] = (k_proj[t] - mean) / sqrt(var + eps) * k_norm_w + k_norm_b
/// and per query four 128-dimensional heads scored against every causal key:
///   score(t, j) = sum_h wI[t][h] * max(0, qI[t][h] . kI[j])
/// The top-k list (2048) is produced only for a context above 2048, as the
/// model uses plain causal attention below that.
///
/// Every pointer is a device pointer; launches are asynchronous on `stream`.
/// Launchers return false, launching nothing, on an unusable argument or a
/// launch error.
namespace superroc::models::nemochonk::rocm {

inline constexpr std::uint32_t kDsaHeads = 16;
inline constexpr std::uint32_t kDsaHeadDim = 256;
inline constexpr std::uint32_t kDsaIndexerHeads = 4;
inline constexpr std::uint32_t kDsaIndexerDim = 128;
inline constexpr std::uint32_t kDsaTopK = 2048;

/// k_cache[start_pos + t] = f16(k_new[t]), same for v. Rows are 256 wide.
bool DsaKvAppend(const float* k_new, const float* v_new, __half* k_cache,
                 __half* v_cache, std::uint32_t tokens,
                 std::uint32_t start_pos, hipStream_t stream);

/// out[t][head][d] over the causal keys above. `key_index` is null for plain
/// causal attention; otherwise row t (stride `key_stride`) holds the keys to
/// consider, and `key_counts` (may be null, then a whole row) bounds the row.
bool DsaAttention(const float* q, const __half* k_cache, const __half* v_cache,
                  float* out, std::uint32_t tokens, std::uint32_t start_pos,
                  std::uint32_t context, const std::int32_t* key_index,
                  const std::int32_t* key_counts, std::uint32_t key_stride,
                  hipStream_t stream, bool fork_leaf = false);

/// key_cache[start_pos + t] = f16(LayerNorm(k_proj[t]; norm_w, norm_b, eps)).
bool DsaIndexerKey(const float* k_proj, const float* norm_w,
                   const float* norm_b, __half* key_cache,
                   std::uint32_t tokens, std::uint32_t start_pos, float eps,
                   hipStream_t stream);

/// The kDsaTopK highest-scoring causal keys per query, as indices into the key
/// cache, plus the count per query (min(kDsaTopK, position + 1)). Order is
/// unspecified; ties may keep any of the equal scores. Only launched for a
/// context above 2048 (returns false below, launching nothing).
bool DsaIndexerTopK(const float* q_index, const float* weights,
                    const __half* key_cache, std::uint32_t tokens,
                    std::uint32_t start_pos, std::uint32_t context,
                    std::int32_t* index_out, std::int32_t* count_out,
                    hipStream_t stream);

}  // namespace superroc::models::nemochonk::rocm

#endif  // SUPERROC_MODELS_NEMOCHONK_KERNELS_ROCM_DSA_HPP_
