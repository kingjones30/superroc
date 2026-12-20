#ifndef SUPERROC_MODELS_NEMOCHONK_KERNELS_ROCM_MOE_HPP_
#define SUPERROC_MODELS_NEMOCHONK_KERNELS_ROCM_MOE_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

/// Latent mixture-of-experts kernels.
///
/// Router, per token over the pre-attention stream read sc:
///   logits = gate_inp * sc (gate_inp F32, 512 x 3072)
///   p = sigmoid(logits);  score = p + bias
///   ids = the 10 experts with the largest score
///   weights = p[ids] / sum(p[ids]) * 3.16
///
/// Routed path, per token:
///   z = ffn_latent_down * sc (768, a dense projection outside these kernels)
///   r = sum_e weights[e] * down_e( act(up_e z) )          768 -> 4096 -> 768
///   act(x) = relu(16 * tanh(x / 16))^2, the clamped squared ReLU
///   out = rmsnorm(r) * routed_norm
/// The experts hold MXFP4 weights in the GGUF block layout: one block is an
/// E8M0 scale byte and 32 E2M1 values as 16 packed bytes (17 bytes), and a
/// row of `cols` values is `cols / 32` blocks. up_exps and down_exps are the
/// expert-0 rows of the stacked tensors; expert e starts at
/// e * kMoeUpExpertBytes / e * kMoeDownExpertBytes. There is no gate matrix:
/// the activation is the clamped squared ReLU above. The shared expert and the latent
/// projections are dense GEMMs and are not part of these kernels.
///
/// Every pointer is a device pointer; launches are asynchronous on `stream`.
/// Launchers return false, launching nothing, on an unusable argument or a
/// launch error.
namespace superroc::models::nemochonk::rocm {

inline constexpr std::uint32_t kMoeExperts = 512;
inline constexpr std::uint32_t kMoeTopK = 10;
inline constexpr std::uint32_t kMoeRouterIn = 3072;
inline constexpr std::uint32_t kMoeLatent = 768;
inline constexpr std::uint32_t kMoeExpertHidden = 4096;
inline constexpr float kMoeWeightsScale = 3.16f;

/// Up to this many tokens MoeRouted takes the quantized-activation path: z and
/// the hidden rows are quantized to q8_1 once and the projections run over
/// (token, slot) and row tiles. Above it the one-block-per-token kernel runs,
/// which keeps the activations in f32.
inline constexpr std::uint32_t kMoeRoutedFastTokens = 8;

/// GGUF MXFP4 block: E8M0 scale, then 32 four-bit values, two per byte.
struct MoeMxfp4Block {
  std::uint8_t e;
  std::uint8_t qs[16];
};
static_assert(sizeof(MoeMxfp4Block) == 17, "GGUF MXFP4 block is 17 bytes");

inline constexpr std::size_t kMoeUpExpertBytes =
    kMoeExpertHidden * (kMoeLatent / 32) * sizeof(MoeMxfp4Block);
inline constexpr std::size_t kMoeDownExpertBytes =
    kMoeLatent * (kMoeExpertHidden / 32) * sizeof(MoeMxfp4Block);

/// ids[t][slot] (10 indices into 512 experts) and weights[t][slot].
bool MoeRouter(const float* sc, const float* gate_inp, const float* bias,
               std::int32_t* ids, float* weights, std::uint32_t tokens,
               hipStream_t stream);

/// z[t][768], the router ids/weights, the stacked MXFP4 experts, and
/// routed_norm[768]; out[t][768] = rmsnorm(sum_e w_e * expert_e(z)) *
/// routed_norm, rmsnorm eps under the root.
bool MoeRouted(const float* z, const std::int32_t* ids,
               const float* weights, const void* up_exps,
               const void* down_exps, const float* routed_norm, float* out,
               std::uint32_t tokens, float eps, hipStream_t stream, bool dedup = false);

}  // namespace superroc::models::nemochonk::rocm

#endif  // SUPERROC_MODELS_NEMOCHONK_KERNELS_ROCM_MOE_HPP_
