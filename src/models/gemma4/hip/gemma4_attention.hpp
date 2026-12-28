// gemma4_attention.hpp — attention operators of gemma4 (PHASE2-SPEC 3.4-3.6).
//
// Owner: the attention lane. The functions below are the contract the
// executor calls; gemma4_attention.hip carries their implementations.
//
// Common rules: attention scale 1.0; online softmax in f32; query head h
// reads KV head h / (q_heads / kv_heads); a sliding query at position p
// reads keys max(0, p - window + 1) .. p and checks the key position, not
// only the ring row; rows are row-major [row][head][head_dim] f32.

#ifndef SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_ATTENTION_HPP_
#define SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_ATTENTION_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/gemma4/hip/gemma4_kernels.hpp"

namespace superroc::models::gemma4::gpu {

/// Sliding block, rows pos0 .. pos0 + n_rows - 1 (3.6). In place on
/// q [n][q_heads][256], k [n][kv_heads][256], v [n][kv_heads][256]:
/// q = rope(rms(q) * q_norm), k = rope(rms(k) * k_norm), v = rms(v) (no
/// weight, no rope); then k and v are written as F16 to ring rows
/// (pos0 + r) % ring.rows. eps = 1e-6 from the config.
Gemma4Status Gemma4QkNormRopeWriteSliding(
    float* q, float* k, float* v, const float* q_norm, const float* k_norm,
    float eps, const Gemma4RopeParams& rope, std::uint32_t pos0,
    std::uint32_t n_rows, std::uint32_t q_heads, const Gemma4RingView& ring,
    hipStream_t stream);

/// Full block, rows pos0 .. pos0 + n_rows - 1 (3.6). In place on
/// q [n][q_heads][512] (q = rope(rms(q) * q_norm) with the factors) and on
/// p [n][kv_heads][512], the K projection: p becomes V-hat = rms(p) (no
/// weight) and is written as F16 to plane rows pos0 + r. K is not stored.
Gemma4Status Gemma4QkNormRopeWriteFull(float* q, float* p, const float* q_norm,
                                       float eps, const Gemma4RopeParams& rope,
                                       std::uint32_t pos0, std::uint32_t n_rows,
                                       std::uint32_t q_heads,
                                       const Gemma4FullPlaneView& plane,
                                       hipStream_t stream);

/// Scratch bytes the decode kernels need for a session of `max_context`.
std::size_t Gemma4AttnDecodeScratchBytes(std::uint32_t max_context,
                                         std::uint32_t q_heads);

/// One query row at position `pos` over the ring (3.4). q [q_heads][256],
/// out [q_heads][256].
Gemma4Status Gemma4AttnSlidingDecode(const float* q, const Gemma4RingView& ring,
                                     std::uint32_t pos, std::uint32_t q_heads,
                                     float* out, void* scratch,
                                     std::size_t scratch_bytes,
                                     hipStream_t stream);

/// n_rows query rows at positions pos0 .. (3.4). The chunk's K/V rows are
/// already in the ring (written before the queries run). q, out
/// [n][q_heads][256]. `lean`: queries, keys and weights are rounded to one half
/// each instead of a pair, for half the products and a shorter softmax.
Gemma4Status Gemma4AttnSlidingPrefill(const float* q,
                                      const Gemma4RingView& ring,
                                      std::uint32_t pos0, std::uint32_t n_rows,
                                      std::uint32_t q_heads, float* out,
                                      hipStream_t stream, bool lean = false,
                                      bool half_out = false);

/// One query row at position `pos` over plane rows 0 .. pos (3.5). For each
/// key t: k = rope_t(f32(vhat_t) * k_norm) with `rope` (running-product
/// angle, factors), score = q . k, value = f32(vhat_t). q, out
/// [q_heads][512]; k_norm [512].
Gemma4Status Gemma4AttnFullDecode(
    const float* q, const Gemma4FullPlaneView& plane, const float* k_norm,
    const Gemma4RopeParams& rope, std::uint32_t pos, std::uint32_t q_heads,
    float* out, void* scratch, std::size_t scratch_bytes, hipStream_t stream);

/// n_rows query rows at positions pos0 .. pos0 + n_rows - 1 over the ring.
/// Every row computes exactly what one Gemma4AttnSlidingDecode at its own
/// position computes (same bits), while each ring K/V row is read once from
/// memory for all the rows that need it. q, out
/// [n_rows][q_heads][256]. Scratch of Gemma4AttnVerifyScratchBytes.
Gemma4Status Gemma4AttnSlidingVerify(const float* q, const Gemma4RingView& ring,
                                     std::uint32_t pos0, std::uint32_t n_rows,
                                     std::uint32_t q_heads, float* out,
                                     void* scratch, std::size_t scratch_bytes,
                                     hipStream_t stream);

/// n_rows query rows at positions pos0 .. over the plane, K formed on read
/// as in Gemma4AttnFullDecode. Every row matches one Gemma4AttnFullDecode at
/// its own position (same bits), and each plane row is loaded once for all
/// the rows. q, out [n_rows][q_heads][512].
Gemma4Status Gemma4AttnFullVerify(
    const float* q, const Gemma4FullPlaneView& plane, const float* k_norm,
    const Gemma4RopeParams& rope, std::uint32_t pos0, std::uint32_t n_rows,
    std::uint32_t q_heads, float* out, void* scratch, std::size_t scratch_bytes,
    hipStream_t stream);

/// Scratch bytes the two verify passes need for `n_rows` rows of a session of
/// `max_context` (at least the one-row decode requirement).
std::size_t Gemma4AttnVerifyScratchBytes(std::uint32_t max_context,
                                         std::uint32_t q_heads,
                                         std::uint32_t n_rows);

/// Bytes of device scratch the full-block prompt pass needs to pre-form the
/// rotated part of K for `n_keys` keys of `kv_heads` KV heads: both halves of
/// each key's leading `rot_pairs` rotating pairs, widened to whole 16-dim
/// k-steps. `rot_pairs` is the leading non-identity pair count of the RoPE
/// factors (the same count the kernels derive from them), 1 .. 256.
std::size_t Gemma4AttnFullPrefillScratchBytes(std::uint32_t n_keys,
                                              std::uint32_t kv_heads,
                                              std::uint32_t rot_pairs);

/// n_rows query rows at positions pos0 .., causal (3.5). Runs on the matrix
/// units; q_heads must be 8 per KV head. With 16-byte-aligned `scratch` of
/// `scratch_bytes` bytes for pos0 + n_rows keys and 49 .. 64 rotating pairs
/// (both model sizes have 64), the pass forms the rotated part of K once into
/// the scratch first and reads each cache row once per four prompt rows;
/// otherwise it forms K where it reads it. The output has the same bits either
/// way. `lean` as in Gemma4AttnSlidingPrefill; it needs the pre-formed keys,
/// and without them the pass stays exact. `half_out` writes tightly packed
/// halves to `out`; only the lean kernel does that.
Gemma4Status Gemma4AttnFullPrefill(
    const float* q, const Gemma4FullPlaneView& plane, const float* k_norm,
    const Gemma4RopeParams& rope, std::uint32_t pos0, std::uint32_t n_rows,
    std::uint32_t q_heads, float* out, void* scratch, std::size_t scratch_bytes,
    std::uint32_t rot_pairs, hipStream_t stream, bool lean = false,
    bool half_out = false);

/// Same pass without pre-formed K (forms K on read).
Gemma4Status Gemma4AttnFullPrefill(
    const float* q, const Gemma4FullPlaneView& plane, const float* k_norm,
    const Gemma4RopeParams& rope, std::uint32_t pos0, std::uint32_t n_rows,
    std::uint32_t q_heads, float* out, hipStream_t stream, bool lean = false);

}  // namespace superroc::models::gemma4::gpu

#endif  // SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_ATTENTION_HPP_
