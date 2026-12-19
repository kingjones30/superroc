// Inkling 2 Loop prefill attention: many query tokens at once over one
// slot's cache, with the relative-position bias and the sink.
#ifndef SUPERROC_MODELS_INKLING2_HIP_INKLING2_PREFILL_ATTENTION_HPP_
#define SUPERROC_MODELS_INKLING2_HIP_INKLING2_PREFILL_ATTENTION_HPP_

#include <cstdint>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace superroc::hip {

// Batched prompt-pass attention over one slot's cache. The K/V planes hold
// the rows of all T tokens already written (head-major planes
// [kv_head][row][head_dim], the V plane after all K planes, same layout as
// the decode kernels).
//
// Query t is position p = pos0 + t; it attends cells i = 0..n-1 with
// n = window ? min(p + 1, window) : p + 1. Cell i holds position p - i, at
// cache row (p - i) % plane_rows when `ring` is set, else the plain position.
// Logit(i) = (q . K) * rsqrt(head_dim) + <bias_col, r[t][h]> - sinks[t][h],
// where bias_col is the min(i, extent) column of bias (bias memory layout
// [extent][rel_dims]: column b at bias[b * rel_dims + d, exactly as
// LaunchInkling2RelTable reads it; the padded bucket b == extent contributes
// 0). The softmax runs over the cells plus the zero-logit sink, exactly as
// LaunchInkling2DecodeAttention. The relative term is computed on the fly
// (no T x (extent + 1) table).
//
// q is [T][heads][head_dim], r [T][heads][rel_dims], sinks [T][heads],
// out [T][heads][head_dim]. heads must be a multiple of kv_heads (each group
// of heads/kv_heads query heads shares one kv head). window == 0 selects full
// attention. Throws before launching on an illegal shape.
void LaunchInkling2PrefillAttention(
    const float* q, const float* k_base, const float* v_base, const float* r,
    const float* bias, const float* sinks, float* out, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t head_dim, std::uint32_t rel_dims,
    std::uint32_t extent, std::uint32_t T, std::uint32_t pos0,
    std::uint32_t plane_rows, std::uint32_t ring, std::uint32_t window,
    hipStream_t stream);

// Matrix-core (WMMA) prefill fork: same contract as
// LaunchInkling2PrefillAttention, but K/V are F16 planes
// ([kv_head][row][head_dim], V planes separate, same layout as the F32
// planes). Supported geometry is fixed: heads 24, kv_heads 8,
// head_dim 128, rel_dims 16 (throws otherwise; use the F32 kernel for other
// shapes). One block per KV head folds its 3 query heads into the row
// dimension; row tiles cover large T. The sink is folded into the
// denominator as exp(sink - m); the relative term applies only to cells
// with distance < extent (other cells get plain q.k); `ring` maps position
// p to row p % plane_rows.
void Inkling2WmmaPrefillAttention(
    const float* q, const __half* k_planes, const __half* v_planes,
    const float* r, const float* bias, const float* sinks, float* out,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t rel_dims, std::uint32_t extent, std::uint32_t T,
    std::uint32_t pos0, std::uint32_t plane_rows, std::uint32_t ring,
    std::uint32_t window, hipStream_t stream, const float* gate = nullptr,
    __half* out16 = nullptr);

// True when this prompt-attention launch takes the transposed kernel, the
// only form that runs the gated f16 epilogue. Same conditions as the
// launcher's transposed branch.
bool Inkling2PrefillAttnBf16(std::uint32_t heads, std::uint32_t kv_heads,
                             std::uint32_t head_dim, std::uint32_t rel_dims,
                             std::uint32_t extent, std::uint32_t window);

// same contract as Inkling2WmmaPrefillAttention, plus an explicit key
// sweep bound. bound_loop = true stops each block's sweep at its latest
// visible key (bit-identical: skipped steps are exact no-ops);
// bound_loop = false sweeps to the end of the chunk (the old behavior).
// Inkling2WmmaPrefillAttention calls this with bound_loop = true unless
// SUPERROC_INK_ATTN_FULLSWEEP=1.
/// Transposed prompt attention (SUPERROC_INK_ATTN_T=1): same inputs and
/// output as Inkling2WmmaPrefillAttention for heads 24 / kv 8 / head_dim 128
/// / rel 16 / extent 1024 (f16 band operands, the three query heads of a KV
/// head per block).
void Inkling2PrefillAttentionT(const float* q, const __half* k_planes,
                               const __half* v_planes, const float* r,
                               const float* bias, const float* sinks,
                               float* out, std::uint32_t extent,
                               std::uint32_t T, std::uint32_t pos0,
                               std::uint32_t plane_rows, std::uint32_t ring,
                               std::uint32_t window, hipStream_t stream,
                               const float* gate = nullptr,
                               __half* out16 = nullptr);
/// SUPERROC_INK_ATTN_T=1 (read per call).
bool Inkling2AttnTOn();
/// Transposed-kernel launches so far in this process.
std::uint64_t& Inkling2AttnTLaunches();

void Inkling2WmmaPrefillAttentionVariant(
    const float* q, const __half* k_planes, const __half* v_planes,
    const float* r, const float* bias, const float* sinks, float* out,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t rel_dims, std::uint32_t extent, std::uint32_t T,
    std::uint32_t pos0, std::uint32_t plane_rows, std::uint32_t ring,
    std::uint32_t window, hipStream_t stream, bool bound_loop,
    const float* gate = nullptr, __half* out16 = nullptr);

// Writes the K and V rows of one token into a slot's F16 head-major planes
// ([head][row][head_dim], V planes separate) at `row`, converting from F32.
void LaunchInkling2KvWriteF16(const float* k, const float* v, __half* k_base,
                              __half* v_base, std::uint32_t kv_heads,
                              std::uint32_t head_dim, std::uint32_t rows,
                              std::uint32_t row, hipStream_t stream);

// R-row (1..8) drop-in for LaunchInkling2KvWriteF16. Grid
// (kv_heads, rows); block (head, r) writes row r's k/v rows into the shared
// planes at plane row pos0 + r (ring: (pos0 + r) % plane_rows). `k`/`v`
// carry per-row strides. Throws when rows is outside 1..8.
void LaunchInkling2KvWriteF16Rows(const float* k, std::uint32_t k_stride,
                                  const float* v, std::uint32_t v_stride,
                                  __half* k_base, __half* v_base,
                                  std::uint32_t kv_heads,
                                  std::uint32_t head_dim,
                                  std::uint32_t plane_rows, std::uint32_t ring,
                                  std::uint32_t pos0, std::uint32_t rows,
                                  hipStream_t stream);

// Decode contract over F16 planes: same inputs/outputs as
// LaunchInkling2DecodeAttention except k_base/v_base are __half planes.
void LaunchInkling2DecodeAttentionF16(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t n_cells, std::uint32_t plane_rows, std::uint32_t ring,
    std::uint32_t pos, std::uint32_t extent, hipStream_t stream);

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_INKLING2_HIP_INKLING2_PREFILL_ATTENTION_HPP_
