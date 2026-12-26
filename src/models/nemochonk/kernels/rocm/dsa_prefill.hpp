#ifndef SUPERROC_MODELS_NEMOCHONK_KERNELS_ROCM_DSA_PREFILL_HPP_
#define SUPERROC_MODELS_NEMOCHONK_KERNELS_ROCM_DSA_PREFILL_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/models/nemochonk/kernels/rocm/dsa.hpp"

/// DSA PREFILL: tiled kernels for the prompt pass. The decode kernels in
/// dsa.hip run one block per (token, head); at hundreds of tokens that
/// re-reads K/V once per head per token. These kernels tile the query
/// dimension so every K/V row is staged once per block and shared.
///
/// Math (CONTRACT §4): 16 query heads of 256 over one KV head of 256,
/// causal, scale 1/16, no RoPE, no q/k norm; y = attn_output input. The
/// indexer keeps an f16 LayerNorm'd 128-wide key per cached position and
/// scores every (query, key) pair with
///   score(t, j) = sum_h wI[t][h] * max(0, qI[t][h] . kI[j]);
/// when the context is above kDsaTopK each query attends only its own
/// top-2048 keys (ties any; entries above the query's position are masked).
///
/// Numerics: QK^T and PV run on f16 WMMA fragments with f32 accumulation
/// and an f32 online softmax, so results are the f16 class of CONTRACT §8
/// (max relative error <= 2e-2 against the f32 oracle).
///
/// Every pointer is a device pointer; launches are asynchronous on
/// `stream`. Launchers return false, launching nothing, on an unusable
/// argument or a launch error.
namespace superroc::models::nemochonk::rocm {

/// Dense causal flash attention over ALL cached positions: out[t][head][d]
/// = softmax over j <= start_pos + t of (q . k_j) * scale applied to v_j.
/// Tiled: 2 tokens x 16 heads per block, key tiles of 16. `context` is the
/// number of valid cache rows; rows at or beyond `start_pos + tokens` are
/// written by the caller (DsaKvAppend) before the call.
bool DsaPrefillAttentionDense(const float* q, const __half* k_cache,
                              const __half* v_cache, float* out,
                              std::uint32_t tokens, std::uint32_t start_pos,
                              std::uint32_t context, hipStream_t stream);

/// Indexer prefill scores: scores[t][j] for every cached key j; entries
/// past the query's position (j > start_pos + t) are -inf, as CONTRACT
/// §4 specifies. `weights` holds wI[t][h] already divided by sqrt(512)
/// (the caller's proj / scale). Row stride of `scores` is `context`.
/// Only for immediate top-k consumption, topk_only permits leaving
/// unobserved scores undefined (future keys and full-retention queries).
bool DsaPrefillIndexerScores(const float* q_index, const float* weights,
                             const __half* key_cache, float* scores,
                             std::uint32_t tokens, std::uint32_t start_pos,
                             std::uint32_t context, hipStream_t stream,
                             bool topk_only = false);

/// Per query the kDsaTopK highest-scoring causal keys, reading the
/// precomputed scores (row stride `context`). Entries above the query's
/// position are never selected; count_out[t] = min(kDsaTopK, pos + 1).
/// Order within a row is unspecified.
bool DsaPrefillIndexerTopk(const float* scores, std::int32_t* index_out,
                           std::int32_t* count_out, std::uint32_t tokens,
                           std::uint32_t start_pos, std::uint32_t context,
                           hipStream_t stream);

/// Both steps above for a whole pass, in as many row blocks as fit into
/// `room` floats at `work`: rows are independent, so the lists are the same
/// for any room. Needs room for 16 rows of `context` scores.
bool DsaPrefillIndexerSelect(const float* q_index, const float* weights,
                             const __half* key_cache, float* work,
                             std::size_t room, std::int32_t* index_out,
                             std::int32_t* count_out, std::uint32_t tokens,
                             std::uint32_t start_pos, std::uint32_t context,
                             hipStream_t stream, bool topk_only = false);

/// Sparse attention: row t attends exactly the keys in index_out row t
/// (stride kDsaTopK), bounded by count_out[t]; keys above the query's
/// position are masked. Two tokens per block; each gathered K/V row
/// serves all 16 heads of its token.
bool DsaPrefillAttentionSparse(const float* q, const __half* k_cache,
                               const __half* v_cache,
                               const std::int32_t* index_out,
                               const std::int32_t* count_out, float* out,
                               std::uint32_t tokens, std::uint32_t start_pos,
                               std::uint32_t context, hipStream_t stream);

/// Layout probe (tests only): one f16 WMMA with the lane fragment loads
/// the kernels use; frags[lane * 8 + l] receives the raw accumulator.
bool DsaPrefillWmmaProbe(const __half* a, const __half* b, float* frags,
                         hipStream_t stream);

}  // namespace superroc::models::nemochonk::rocm

#endif  // SUPERROC_MODELS_NEMOCHONK_KERNELS_ROCM_DSA_PREFILL_HPP_
