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
/// the activation is the clamped squared ReLU above. The shared expert and the
/// latent projections are dense GEMMs and are not part of these kernels.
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
/// floor: slots holding less than this share of their token's routing weight
/// get weight 0; with leave_out their id is -2 (no expert) instead of the
/// real id. No renormalising of the others. Unset or 0 keeps every byte as
/// today.
bool MoeRouter(const float* sc, const float* gate_inp, const float* bias,
               std::int32_t* ids, float* weights, std::uint32_t tokens,
               hipStream_t stream, float floor = 0.0f, bool leave_out = false);

/// The router floor clamp every launcher applies: with ten slots the largest
/// share is at least a tenth, so a floor above 0.1 could drop the largest
/// slot, and a negative floor drops nothing.
inline float MoeClampFloor(float floor) {
  if (floor < 0.0f) {
    return 0.0f;
  }
  if (floor > 0.1f) {
    return 0.1f;
  }
  return floor;
}

/// Kept test for one router slot, against limit = floor * token sum. The
/// clamp above keeps the largest probability slot passing: its share is at
/// least a tenth, whichever slot holds it, so no caller keeps a slot by its
/// position.
inline __host__ __device__ bool MoeFloorKept(float prob, float limit) {
  return !(prob < limit);
}

/// z[t][768], the router ids/weights, the stacked MXFP4 experts, and
/// routed_norm[768]; out[t][768] = rmsnorm(sum_e w_e * expert_e(z)) *
/// routed_norm, rmsnorm eps under the root.
bool MoeRouted(const float* z, const std::int32_t* ids, const float* weights,
               const void* up_exps, const void* down_exps,
               const float* routed_norm, float* out, std::uint32_t tokens,
               float eps, hipStream_t stream, bool dedup = false);

}  // namespace superroc::models::nemochonk::rocm

#endif  // SUPERROC_MODELS_NEMOCHONK_KERNELS_ROCM_MOE_HPP_
