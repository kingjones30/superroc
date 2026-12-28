// gemma4_ops.hpp — the small elementwise operators of the gemma4 step that no
// shared kernel provides: the embedding scale, the router input scaling, the
// residual + per-block output scale and the final logit soft cap.

#ifndef SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_OPS_HPP_
#define SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_OPS_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>

#include "src/core/hip/split_head.hpp"
#include "src/models/gemma4/hip/gemma4_kernels.hpp"

namespace superroc::models::gemma4::gpu {

/// x[i] = x[i] * s for n elements.
Gemma4Status Gemma4Scale(float* x, std::size_t n, float s, hipStream_t stream);

/// Router input of `rows` rows of width `dim`: out = (rms(x) * s) * vec,
/// the norm without a weight, eps from the config.
Gemma4Status Gemma4RouterInput(const float* x, const float* vec, float s,
                               float eps, std::size_t dim, std::size_t rows,
                               float* out, hipStream_t stream);

/// out[i] = (a[i] + b[i]) * (*scale) for n elements (`scale` is a device
/// pointer to one float: the block's layer_output_scale).
Gemma4Status Gemma4AddScale(const float* a, const float* b, const float* scale,
                            std::size_t n, float* out, hipStream_t stream);

/// x[i] = tanhf(x[i] * (1 / cap)) * cap for n elements.
Gemma4Status Gemma4Softcap(float* x, std::size_t n, float cap,
                           hipStream_t stream);

/// The tied output head's rows with the cap above, for the two-stage head
/// (split_head.hpp): LaunchGEMV for one input, LaunchBatchedQuantGEMMFp32 for
/// more. Null for a format without row code.
std::unique_ptr<superroc::hip::split_head::Rows> Gemma4SplitHeadRows(
    const void* embd, superroc::core::GgmlType type, std::size_t vocab,
    std::size_t width, float cap);

/// The attention tail of one decode row in one launch: the post-attention
/// norm of `o` (weight `w_post_attn`), the residual `attn_out = normed + x`,
/// then one square sum of `attn_out` that feeds three outputs: `m_out` = the
/// norm with `w_ffn_norm`, `moe_in_out` = the norm with `w_pre_ffw2`, and
/// `router_in_out` = ((attn_out * 1 / sqrt(mean + eps)) * router_s) *
/// w_router_scale (the router input formula). Every output equals the
/// unfused sequence -- the shared RMS norm, the shared residual add, the
/// router input -- bit for bit. `attn_post_norm_out` is optional (a trace);
/// the other outputs are required. The output buffers must not alias the
/// inputs.
Gemma4Status Gemma4AttnTail(const float* o, const float* x,
                            const float* w_post_attn, const float* w_ffn_norm,
                            const float* w_router_scale, float router_s,
                            const float* w_pre_ffw2, float eps, std::size_t dim,
                            float* attn_post_norm_out, float* attn_out,
                            float* m_out, float* router_in_out,
                            float* moe_in_out, hipStream_t stream);

/// The attention tail of `rows` rows in one launch (one block per row):
/// every row runs Gemma4AttnTail's exact body on its own row (bit-identical
/// per row). All row pointers are [rows][dim]; `attn_post_norm_out` may be
/// null.
Gemma4Status Gemma4AttnTailRows(
    const float* o, const float* x, const float* w_post_attn,
    const float* w_ffn_norm, const float* w_router_scale, float router_s,
    const float* w_pre_ffw2, float eps, std::size_t dim, std::uint32_t rows,
    float* attn_post_norm_out, float* attn_out, float* m_out,
    float* router_in_out, float* moe_in_out, hipStream_t stream);

/// The attention tail of `rows` rows with half-precision `o`, `m_out` and
/// `moe_in_out`. Arithmetic matches Gemma4AttnTailRows; `attn_out` and
/// `router_in_out` stay F32.
Gemma4Status Gemma4AttnTailRowsHalf(
    const __half* o, const float* x, const float* w_post_attn,
    const float* w_ffn_norm, const float* w_router_scale, float router_s,
    const float* w_pre_ffw2, float eps, std::size_t dim, std::uint32_t rows,
    float* attn_out, __half* m_out, float* router_in_out, __half* moe_in_out,
    hipStream_t stream);

/// The feed-forward tail of one decode row in one launch: the norm of `moe`
/// (weight `w_post_ffw2`) into `ffn_moe_out`, the residual
/// `combined = m + normed_moe`, the norm of `combined` (weight `w_post_ffw`)
/// into `post_norm_out`, and `x_out = (post_norm + attn_out) * layer_scale`
/// (`layer_scale` is a device pointer to one float). Every output equals the
/// unfused sequence -- the shared RMS norm, the shared residual add, the
/// shared add-and-scale -- bit for bit. The three traced outputs may be
/// null; `x_out` is required. `x_out` is also used as the second norm's
/// scratch, so no output may alias an input and `ffn_moe_out`,
/// `combined_out` and `post_norm_out` must each be distinct from `x_out`.
Gemma4Status Gemma4FfnTail(const float* moe, const float* m,
                           const float* attn_out, const float* w_post_ffw2,
                           const float* w_post_ffw, const float* layer_scale,
                           float eps, std::size_t dim, float* ffn_moe_out,
                           float* combined_out, float* post_norm_out,
                           float* x_out, hipStream_t stream);

/// The feed-forward tail of `rows` rows in one launch (one block per row):
/// every row runs Gemma4FfnTail's exact body on its own row (bit-identical
/// per row). All row pointers are [rows][dim]; the three traced outputs may
/// be null.
Gemma4Status Gemma4FfnTailRows(const float* moe, const float* m,
                               const float* attn_out, const float* w_post_ffw2,
                               const float* w_post_ffw,
                               const float* layer_scale, float eps,
                               std::size_t dim, std::uint32_t rows,
                               float* ffn_moe_out, float* combined_out,
                               float* post_norm_out, float* x_out,
                               hipStream_t stream);

/// The feed-forward tail of `rows` rows. `dense` is half-precision and is
/// RMS-normed with `w_post_ffw1` before the residual with the expert branch.
Gemma4Status Gemma4FfnTailRowsHalf(
    const float* moe, const __half* dense, const float* attn_out,
    const float* w_post_ffw1, const float* w_post_ffw2, const float* w_post_ffw,
    const float* layer_scale, float eps, std::size_t dim, std::uint32_t rows,
    float* x_out, hipStream_t stream);

/// RMS norm of `rows` F32 rows of width `dim`, stored as halves. The
/// arithmetic is the first norm of the attention tail.
Gemma4Status Gemma4NormRowsHalf(const float* x, const float* w, float eps,
                                std::size_t dim, std::uint32_t rows,
                                __half* out, hipStream_t stream);

/// One matrix of a grouped verify GEMV. `w` is the FP4 weight, `row_bytes`
/// is the stored stride of one output row, `rows` is the output length and
/// `y` is token-major `[m][rows]`.
struct Gemma4QkvDesc {
  const void* w{nullptr};
  std::size_t row_bytes{0};
  int rows{0};
  float* y{nullptr};
};

/// One Q8_1 quantisation of `x` (`m` rows of `k` floats) and one grouped
/// verify GEMV over `count` matrices (1..3) that share that copy. `xq`
/// receives `m * k` int8 codes and `xd` receives `m * (k / 32)` scales;
/// both are caller scratch. Each wave runs the per-pair body of the verify
/// GEMV the existing rows dispatch launches for this `m` (the 32-thread
/// pair kernel for 2..8, the two-wave form for 9..16), so every output row
/// matches `superroc_fp4_gemv_verify_m_xq` of the same floats. Refuses
/// (`kBadArgument`) outside that dispatch: `m` is 2..16, `k` is a positive
/// multiple of 32, and the type is 100 or 101.
Gemma4Status Gemma4QkvVerifyGroup(int qtype, const Gemma4QkvDesc* desc,
                                  int count, const float* x, std::int8_t* xq,
                                  float* xd, int k, int m, hipStream_t stream);

}  // namespace superroc::models::gemma4::gpu

#endif  // SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_OPS_HPP_
