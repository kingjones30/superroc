// LFM2 short-conv + MoE-router GPU kernels (decode/prefill/router).
#ifndef SUPERROC_MODELS_LFM2_HIP_LFM2_KERNELS_HPP_
#define SUPERROC_MODELS_LFM2_HIP_LFM2_KERNELS_HPP_

#include <cstddef>
#include <cstdint>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace superroc::hip {

// LFM2: host launch result. `error` is a static string when ok is false.
struct Lfm2LaunchStatus {
  bool ok{false};
  const char* error{nullptr};
};

// LFM2: short-conv decode, one token. bcx = in_proj output [3*hidden]:
// B = bcx[0..H), C = bcx[H..2H), X = bcx[2H..3H).
// conv_w = F32 [hidden][l_cache] (tap k of channel c at c*l_cache + k).
// state = [(l_cache-1)][hidden], column 0 oldest.
// For each channel c: bx = B[c]*X[c];
// acc = conv_w[c*L + L-1]*bx + sum_{j<L-1} conv_w[c*L + j]*state[j*H + c];
// y[c] = C[c]*acc; then state columns shift left by one and
// state[(L-2)*H + c] = bx.
Lfm2LaunchStatus LaunchLfm2ShortConvDecode(const float* bcx,
                                           const float* conv_w, float* state,
                                           float* y, std::uint32_t hidden,
                                           std::uint32_t l_cache,
                                           hipStream_t stream);

// LFM2: short-conv prefill, n_tokens rows, token-major: bcx
// [n_tokens][3*hidden], y [n_tokens][hidden]. Same math applied token after
// token (the window for token t is: the incoming state columns, then the bx of
// tokens 0..t). On return the state holds the last l_cache-1 bx columns of the
// whole window (for n_tokens >= l_cache-1 that is the last l_cache-1 tokens'
// bx).
Lfm2LaunchStatus LaunchLfm2ShortConvPrefill(const float* bcx,
                                            const float* conv_w, float* state,
                                            float* y, std::uint32_t hidden,
                                            std::uint32_t l_cache,
                                            std::uint32_t n_tokens,
                                            hipStream_t stream);

// LFM2: in-pass prompt checkpoint for one conv layer. bcx holds this chunk's
// in-projection rows [n_chunk][3*hidden]; state_in is the layer's incoming
// conv slot, state_out its checkpoint slot. Writes the state as of the
// chunk's row n_tokens (same rows the state kernel writes for an n_tokens
// chunk), before the layer's own state kernel overwrites the live slot.
Lfm2LaunchStatus LaunchLfm2ShortConvCheckpoint(
    const float* bcx, const float* state_in, float* state_out,
    std::uint32_t hidden, std::uint32_t l_cache, std::uint32_t n_tokens,
    hipStream_t stream);

// LFM2: MoE router, one token. gate_inp = F32 [n_expert][k]
// (row e at gate_inp + e*k), bias = F32 [n_expert].
// logits[e] = dot(gate_inp row e, x); p[e] = 1/(1+exp(-logits[e]));
// sel[e] = p[e] + bias[e];
// ids = the n_used experts with the largest sel, in descending sel order
// (equal sel: lower id first);
// weights[i] = p[ids[i]] / max(sum_i p[ids[i]], 6.103515625e-5).
// (bias selects only; it never enters the weights.)
Lfm2LaunchStatus LaunchLfm2MoeRoute(const float* x, const float* gate_inp,
                                    const float* bias, std::uint32_t k,
                                    std::uint32_t n_expert,
                                    std::uint32_t n_used, float* logits,
                                    int* ids, float* weights,
                                    hipStream_t stream);

// Same one-token router as LaunchLfm2MoeRoute, but gate_inp_f16 points at an
// F16 copy of the gate matrix ([n_expert][k] halves, round-to-nearest-even
// from the F32 weights). Same pick kernel and ids/weights math; only the
// logits dot reads F16. Requires k % 8 == 0.
Lfm2LaunchStatus LaunchLfm2MoeRouteF16(const float* x, const void* gate_inp_f16,
                                       const float* bias, std::uint32_t k,
                                       std::uint32_t n_expert,
                                       std::uint32_t n_used, float* logits,
                                       int* ids, float* weights,
                                       hipStream_t stream);

// Elementwise F32 -> F16 copy, n elements, round to nearest even.
Lfm2LaunchStatus LaunchF32ToF16Copy(const float* src, void* dst_f16,
                                    std::size_t n, hipStream_t stream);

// LFM2: tiled fp32 flash-attention prefill for head_dim 64 / GQA.
// q/out are [batch][heads][64]; the KV cache is fp32 head-major
// (k_cache[((layer*kv_heads+kvh)*max_ctx+pos)*64+d], v_cache = k_cache+plane).
// Query row r is at absolute position start_pos+r and attends [0,start_pos+r]
// with scale 1/sqrt(64). Head-dim 64 fixed; requires heads/kv_heads == 4.
Lfm2LaunchStatus LaunchLfm2PrefillAttention(
    const float* q, const float* k_cache, const float* v_cache, float* out,
    std::uint32_t layer, std::uint32_t start_pos, std::uint32_t batch,
    std::uint32_t max_ctx, std::uint32_t heads, std::uint32_t kv_heads,
    hipStream_t stream);

// LFM2: the same prefill attention over the fp16 token-major cache
// (element ((layer*max_ctx+pos)*kv_heads+kvh)*64+d, V plane = K + plane).
Lfm2LaunchStatus LaunchLfm2PrefillAttentionF16(
    const float* q, const std::uint16_t* k_cache, const std::uint16_t* v_cache,
    float* out, std::uint32_t layer, std::uint32_t start_pos,
    std::uint32_t batch, std::uint32_t max_ctx, std::uint32_t heads,
    std::uint32_t kv_heads, hipStream_t stream);

// LFM2: batched fp16 KV write. k/v are [batch][kv] fp32 (kv =
// kv_heads*head_dim); row r lands at token-major row layer*max_ctx +
// start_pos + r. Round to nearest even.
Lfm2LaunchStatus LaunchLfm2BatchedWriteKvF16(
    const float* k, const float* v, std::uint16_t* k_cache,
    std::uint16_t* v_cache, std::uint32_t layer, std::uint32_t start_pos,
    std::uint32_t batch, std::uint32_t max_ctx, std::uint32_t kv,
    hipStream_t stream);

// LFM2: WMMA causal prefill for the 1.2B shape (32 query heads, 8 KV heads,
// head_dim 64) over the fp16 token-major planes. Same contract as
// LaunchLfm2PrefillAttentionF16; fp32 accumulation, exact 1/sqrt(64) Q scale.
Lfm2LaunchStatus LaunchLfm2WmmaAttention64(
    const float* q, const std::uint16_t* k_cache, const std::uint16_t* v_cache,
    float* out, std::uint32_t layer, std::uint32_t start_pos,
    std::uint32_t batch, std::uint32_t max_ctx, hipStream_t stream);

// LFM2: MoE router, n_tokens rows: x [n_tokens][k],
// logits [n_tokens][n_expert], ids/weights [n_tokens][n_used]. Same math per
// row.
Lfm2LaunchStatus LaunchLfm2MoeRouteBatch(
    const float* x, const float* gate_inp, const float* bias, std::uint32_t k,
    std::uint32_t n_expert, std::uint32_t n_tokens, std::uint32_t n_used,
    float* logits, int* ids, float* weights, hipStream_t stream);

// Pick half of the batch route for callers that already computed
// logits [n_tokens][n_expert] (e.g. with a GEMM). Same pick kernel,
// same ids/weights math as LaunchLfm2MoeRouteBatch.
Lfm2LaunchStatus LaunchLfm2MoePickBatch(const float* logits, const float* bias,
                                        std::uint32_t n_expert,
                                        std::uint32_t n_tokens,
                                        std::uint32_t n_used, int* ids,
                                        float* weights, hipStream_t stream);

// LFM2: hidden += add, then out = RMSNorm(hidden, eps) * weight, in one
// 256-thread block. Same arithmetic as LaunchResidualAdd followed by
// LaunchRMSNorm (generic RMSNormKernel<>), so the result is bit-identical;
// one launch instead of two. weight may be null (scale 1).
// Rows form of LaunchLfm2AddRMSNorm: `rows` consecutive rows of `dim` floats
// in one launch, each row bit-identical to its own launch.
Lfm2LaunchStatus LaunchLfm2AddRMSNormRows(float* hidden, const float* add,
                                          const float* weight, float* out,
                                          std::uint32_t rows, std::uint32_t dim,
                                          float eps, hipStream_t stream);

Lfm2LaunchStatus LaunchLfm2AddRMSNorm(float* hidden, const float* add,
                                      const float* weight, float* out,
                                      std::uint32_t dim, float eps,
                                      hipStream_t stream);

// LFM2 (SUPERROC_FLINT_FUSE_QUANT): LaunchLfm2AddRMSNorm plus a Q8_1 copy of
// the result written into qs/ds with the exact per-32-block loop of
// superroc_fp4_k_q8_1_quant (one serial thread per block, signed-magnitude max,
// d = max/127, roundf(x*1/d)), so a consumer reusing that Q8_1 skips its own
// quantise launch. Norm output is unchanged; dim % 32 == 0 required.
Lfm2LaunchStatus LaunchLfm2AddRMSNormQ8(float* hidden, const float* add,
                                        const float* weight, float* out,
                                        std::int8_t* qs, float* ds,
                                        std::uint32_t dim, float eps,
                                        hipStream_t stream);

// LFM2 (SUPERROC_FLINT_FUSE_RESADD): hidden += (add_a + add_b), then
// out = RMSNorm(hidden) * weight, in one 256-thread block. The additions use
// the same operand order as LaunchResidualAdd(add_a, add_b) followed by
// LaunchLfm2AddRMSNorm, so the result is bit-identical; one launch fewer.
Lfm2LaunchStatus LaunchLfm2Add2RMSNorm(float* hidden, const float* add_a,
                                       const float* add_b, const float* weight,
                                       float* out, std::uint32_t dim, float eps,
                                       hipStream_t stream);

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_LFM2_HIP_LFM2_KERNELS_HPP_
