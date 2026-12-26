#pragma once

// NemoChonk GDP layer (gated delta rule, three sub-steps per token), ROCm
// device entry points. Every launcher takes device pointers, the token count
// and the stream. The shapes are fixed by the model contract
// (CONTRACT-nemochonk.md §3): 24 heads, 128 key dims, 64 value dims, a 4-tap
// depthwise conv over 16896 channels and a 64 x 128 delta state.
//
// The front end (conv + SiLU + norms) writes one packed buffer in three
// head-major planes, which is what both recurrence kernels read:
//   q plane  [24][T][128]  F16 at element 0
//   k plane  [24][3T][128] F16 at element 24*T*128      (row = token*3+step)
//   v plane  [24][3T][64]  F32 right after the k plane
// Only q/k travel as F16 (the recurrence converts them to F16 for its matrix
// work either way); v stays F32 so its rounding adds nothing to the accepted
// F16-path error. GdpPackedBytes(tokens) is the total buffer size. The plane
// offsets depend on the token count of the call that filled the buffer, so a
// packed buffer belongs to one token count; callers run one segment at a
// time. Packed launchers take the buffer as __half* (its first plane).

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace superroc::models::nemochonk::rocm {

// GDP geometry.
inline constexpr int kGdpHeads = 24;
inline constexpr int kGdpKeyDim = 128;
inline constexpr int kGdpValueDim = 64;
inline constexpr int kGdpSubSteps = 3;
inline constexpr int kGdpConvTaps = 4;
inline constexpr int kGdpQWidth = kGdpHeads * kGdpKeyDim;     // 3072
inline constexpr int kGdpKWidth = kGdpSubSteps * kGdpQWidth;  // 9216
inline constexpr int kGdpVWidth =
    kGdpSubSteps * kGdpHeads * kGdpValueDim;  // 4608
inline constexpr int kGdpChannels =
    kGdpQWidth + kGdpKWidth + kGdpVWidth;  // 16896
// Offsets of the q, k and v regions inside one projection row.
inline constexpr int kGdpKOffset = kGdpQWidth;                  // 3072
inline constexpr int kGdpVOffset = kGdpQWidth + kGdpKWidth;     // 12288
inline constexpr int kGdpGateWidth = kGdpHeads * kGdpValueDim;  // 1536
inline constexpr int kGdpBetaWidth = kGdpSubSteps * kGdpHeads;  // 72
inline constexpr int kGdpConvStateRows = kGdpConvTaps - 1;      // 3

/// Byte size of the packed buffer for `tokens` tokens (q, k and v planes in
/// that order; see the file comment for the layout).
std::size_t GdpPackedBytes(int tokens);

/// Causal depthwise conv over kGdpChannels channels, SiLU, the per-head L2
/// norms of q and of every k sub-step (eps 1e-6), and the beta/g scalars, in
/// one pass over the projection rows.
///   x         [T][16896]        conv input (the q/k/v projection rows)
///   weight    [16896][4]        ssm_conv1d, tap-contiguous per channel
///   state_in  [3][16896]        previous three inputs, oldest row first
///   beta_in   [T][72]           ssm_beta x, step-major (s*24 + h)
///   alpha_in  [T][24]           ssm_alpha x
///   dt_b      [24]              ssm_dt bias
///   ssm_a     [24]              ssm_a (<= 0)
///   packed    GdpPackedBytes(T) bytes: q/k normed (F16), v untouched (F32)
///   state_out [3][16896]        the last three inputs after T rows; may
///                               alias state_in
///   beta_out  [T][72]           sigmoid(beta_in); may alias beta_in
///   g_out     [T][24]           softplus(alpha + dt_b) * ssm_a (<= 0)
/// The conv tap order matches the state rows: tap 3 multiplies the current
/// input, so a row's value is silu(sum_k weight[c][k] * win[t-3+k][c]) with
/// win[-3..-1] taken from the state rows.
void GdpConvPrepLauncher(const float* x, const float* weight,
                         const float* state_in, const float* beta_in,
                         const float* alpha_in, const float* dt_b,
                         const float* ssm_a, __half* packed, float* state_out,
                         float* beta_out, float* g_out, int tokens,
                         hipStream_t stream);

/// As above, with contiguous Q[T][3072], K[T][9216], V[T][4608] planes.
/// With `x_half` the planes are halves at the same element offsets (half
/// the bytes); the convolution state stays F32 either way.
void GdpPlanePrepLauncher(const float* x, const float* weight,
                          const float* state_in, const float* beta_in,
                          const float* alpha_in, const float* dt_b,
                          const float* ssm_a, __half* packed, float* state_out,
                          float* beta_out, float* g_out, int tokens,
                          hipStream_t stream, bool x_half = false);

/// The same front end in two steps over F32 mixed rows (the layout every
/// channel of one token in one [16896] row: q at [h*128], k step s at
/// 3072 + s*3072 + h*128, v step s at 12288 + s*1536 + h*64). Kept for
/// callers that stage the projections as mixed rows; GdpConvPrepLauncher is
/// the one-pass form.
///   x, weight, state_in as above; out [T][16896] silu(conv) rows (not
///   normalised), must not alias x; state_out may alias state_in.
void GdpConvSiluLauncher(const float* x, const float* weight,
                         const float* state_in, float* out, float* state_out,
                         int tokens, hipStream_t stream);

/// L2-normalises q and every k sub-step in place inside the F32 mixed rows
/// (eps 1e-6) and derives beta_out / g_out as in GdpConvPrepLauncher.
void GdpPrepLauncher(float* mixed, const float* beta_in, const float* alpha_in,
                     const float* dt_b, const float* ssm_a, float* beta_out,
                     float* g_out, int tokens, hipStream_t stream);

/// The mixed-row front end in one launch for small batches, reading the
/// three projection results straight from their separate contiguous planes:
///   q [T][3072], k [T][9216], v [T][4608], as the layer's projections
///   produce them.
/// It packs `mixed` ([T][16896], the layout QkvPack writes) when non-null,
/// then computes the same conv+SiLU rows as GdpConvSiluLauncher and the
/// same in-place q/k norms and beta/g scalars as GdpPrepLauncher into
/// `conved` ([T][16896], normalised), updates `state_out` like the conv
/// state kernel, and derives beta_out / g_out as GdpPrepLauncher does; the
/// values equal that two-step chain bit for bit.
void GdpSmallFrontLauncher(const float* q, const float* k, const float* v,
                           const float* weight, const float* state_in,
                           const float* beta_in, const float* alpha_in,
                           const float* dt_b, const float* ssm_a, float* mixed,
                           float* conved, float* state_out, float* beta_out,
                           float* g_out, int tokens, hipStream_t stream,
                           bool fork_leaf = false);

/// Three gated-delta sub-steps per token against the 64 x 128 state.
///   packed  from GdpConvPrepLauncher for the same token count
///   beta    [T][72]           sigmoid beta, step-major
///   g       [T][24]           log decay (<= 0)
///   state   [24][64][128]     in/out delta state
///   o       [T][24][64]       post-read output, scaled by 1/sqrt(128)
/// The decay multiplies the state on sub-step 0 only; o is read from the
/// state after sub-step 2.
void GdpRecurrentLauncher(const __half* packed, const float* beta,
                          const float* g, float* state, float* o, int tokens,
                          hipStream_t stream);

/// The same recurrence over F32 mixed rows from GdpConvSiluLauncher +
/// GdpPrepLauncher (q/k already L2-normalised, v untouched).
void GdpRecurrentLauncher(const float* mixed, const float* beta, const float* g,
                          float* state, float* o, int tokens,
                          hipStream_t stream, bool fork_leaf = false);

/// Chunked prefill of the same recurrence, with the epilogue folded in. The
/// rows of one chunk are the sub-steps of its tokens in sequence (token 0
/// step 0, step 1, step 2, token 1 step 0, ...), so the chunk is a plain
/// gated delta rule over its rows and the 64 x 128 state is read once per
/// chunk instead of per row. 32 rows per chunk; the same packed, beta and g
/// inputs as GdpRecurrentLauncher, and q is read only on a token's third
/// sub-step, so o gets exactly one row per token.
///   gate    [T][1536]        attn_gate x (only read when epi != nullptr)
///   norm_w  [1536]           ssm_norm    (only read when epi != nullptr)
///   o       [T][24][64]      pre-epilogue output; may be nullptr
///   epi     [T][1536]        o * silu(gate) with the per-head RMSNorm and
///                            ssm_norm applied; may be nullptr
void GdpChunkPrefillLauncher(const __half* packed, const float* beta,
                             const float* g, const float* gate,
                             const float* norm_w, float* state, float* o,
                             float* epi, int tokens, hipStream_t stream);

/// The same chunked prefill over F32 mixed rows.
void GdpChunkPrefillLauncher(const float* mixed, const float* beta,
                             const float* g, float* state, float* o, int tokens,
                             hipStream_t stream);

/// o * silu(gate), per-head RMSNorm over the 64 value dims (eps 1e-5), then
/// the ssm_norm scale.
///   o       [T][24][64]
///   gate    [T][1536]        attn_gate x, head-major
///   norm_w  [1536]           ssm_norm
///   out     [T][1536]
/// With `half`, `out` receives T * 1536 halves (rounded as CastToFp16Vec8
/// does) for a projection that reads halves.
void GdpEpilogueLauncher(const float* o, const float* gate, const float* norm_w,
                         float* out, int tokens, hipStream_t stream,
                         bool half = false);

/// Verify rollback state snapshots across all gated-delta-product blocks.
/// The pointer tables hold one entry per block in block order (pointers to
/// that block's convolution history and delta state); snapshot and streams
/// hold the contiguous copy in the engine's layout: per block the conv then
/// delta state, then the residual streams. Sizes are in float4 vectors, so
/// every region must be 16-byte aligned and a multiple of 16 bytes.
void GdpSnapshotCopyLauncher(float* const* conv_ptrs, float* const* delta_ptrs,
                             std::uint32_t blocks, const float* streams,
                             float* snapshot, std::uint32_t conv_vecs,
                             std::uint32_t delta_vecs,
                             std::uint32_t stream_vecs, hipStream_t stream);

void GdpSnapshotRestoreLauncher(float* const* conv_ptrs,
                                float* const* delta_ptrs, std::uint32_t blocks,
                                float* streams, const float* snapshot,
                                std::uint32_t conv_vecs,
                                std::uint32_t delta_vecs,
                                std::uint32_t stream_vecs, hipStream_t stream);

}  // namespace superroc::models::nemochonk::rocm
