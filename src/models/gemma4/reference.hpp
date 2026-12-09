#ifndef SUPERROC_MODELS_GEMMA4_REFERENCE_HPP_
#define SUPERROC_MODELS_GEMMA4_REFERENCE_HPP_

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "src/models/gemma4/weights.hpp"

namespace superroc::models::gemma4 {

/// How the reference rounds the operands of its matrix products and of the
/// GELU.
enum class Numerics : std::uint8_t {
  /// The reference engine's CPU arithmetic: every weight's activation row
  /// is first converted to that weight's dot-product type (32-wide 8-bit
  /// blocks with a half scale for the 8-bit and 4-bit ROCm formats and Q8_0,
  /// 256-wide 8-bit blocks with an f32 scale for Q6_K, half for F16 weights,
  /// unchanged for F32), and the GELU reads a half-precision table (half in,
  /// half out) inside (-10, 10). This is the mode the parity check against
  /// the reference engine runs.
  kEngineMatch,
  /// Plain float32: activations enter every product unrounded, the GELU is
  /// the exact tanh formula in f32.
  kFloat,
};

struct ReferenceOptions {
  Numerics numerics{Numerics::kEngineMatch};
  /// Positions the KV history can hold.
  std::uint32_t max_context{4096};
  /// How many times a routed expert's output is multiplied by its
  /// ffn_down_exps.scale entry before the routing weight. The model applies
  /// the per-expert scale once; 2 reproduces a reference engine revision
  /// that applies it inside its expert product and once more afterwards.
  std::uint32_t expert_scale_applications{1};
  /// Accumulate the matrix products in f32 instead of double: the same
  /// arithmetic rounded in another order. A sensitivity probe only: the
  /// distance between the two settings is the floor any two correct
  /// implementations of this graph can reach.
  bool float_accumulation{false};
};

/// Float32 CPU reference of the gemma4 text graph (Gemma 4 26B-A4B). It pins
/// the semantics every GPU path must reproduce: the scaled token embedding,
/// the sliding-window and full-attention blocks with their per-head q/k RMS
/// norms, the weightless V norm, the shared K/V projection of full layers,
/// NEOX RoPE with the per-frequency factors on full layers, attention scale
/// 1.0, the sandwich norms, the dense GELU branch, the routed experts with
/// their router normalisation and per-expert scale, the per-layer output
/// scale, the tied output head and the final logit soft cap.
///
/// Dot products and sums of squares accumulate in double with each product
/// rounded to f32 first; elementwise operations are f32 in the reference
/// engine's order. Weights are decoded row by row from the mapped file.
/// A batch of positions decodes each weight row once and applies it to every
/// position; the accumulation order of each dot product does not depend on
/// the batch, so a batched prompt pass and token-by-token steps give the
/// same bits.
///
/// State: the whole K and V history, f32, per layer: [position][kv head]
/// [head dim]. On full layers K and V share one projection but not their
/// stored values: K = rope(rms_norm(p) * k_norm), V = rms_norm(p) without a
/// weight and without RoPE.
class ReferenceModel {
public:
  /// Receives (block, name, data, width, rows) for every traced tensor of a
  /// Forward call: `rows` positions of `width` floats. `block` is -1 for
  /// tensors outside the blocks. The names are the reference engine's
  /// callback names, so the two sides can be compared layer by layer.
  using Trace = std::function<void(std::int32_t, const char*, const float*,
                                   std::size_t, std::size_t)>;

  ReferenceModel(const Weights& weights, ReferenceOptions options);

  void SetTrace(Trace trace) { trace_ = std::move(trace); }

  /// Runs `tokens` at positions Position() .. Position() + n - 1. With
  /// `all_logits` every position's logits are written (n x vocab, row-major),
  /// otherwise only the last position's (1 x vocab).
  [[nodiscard]] bool Forward(std::span<const std::int32_t> tokens,
                             bool all_logits, std::vector<float>& logits,
                             std::string* error_msg = nullptr);

  /// One token at the next position; `logits` receives the vocabulary.
  [[nodiscard]] bool Step(std::int32_t token, std::vector<float>& logits,
                          std::string* error_msg = nullptr) {
    return Forward(std::span<const std::int32_t>(&token, 1), true, logits,
                   error_msg);
  }

  [[nodiscard]] std::uint32_t Position() const noexcept { return position_; }
  /// Bytes of K and V history held at the current position (f32).
  [[nodiscard]] std::uint64_t StateBytes() const noexcept;
  void Reset() noexcept { position_ = 0; }

private:
  struct LayerCache {
    std::vector<float> k;  ///< [max_context][kv heads][head dim]
    std::vector<float> v;  ///< [max_context][kv heads][head dim]
  };

  void MatMul(const TensorRef& t, std::uint64_t expert, const float* x,
              std::size_t n, float* y) const;
  void Gelu(const float* gate, const float* up, float* out,
            std::size_t n) const;
  void Attention(std::uint32_t layer, std::size_t n, std::uint32_t pos0);
  void Moe(const LayerWeights& l, std::uint32_t layer, std::size_t n);
  void Emit(std::int32_t block, const char* name, const float* data,
            std::size_t width, std::size_t rows) const;

  const Weights& w_;
  const Config& c_;
  ReferenceOptions opt_;
  std::uint32_t position_{0};
  Trace trace_;
  std::vector<LayerCache> cache_;
  /// The reference engine's GELU table: half(gelu(half value)) per code.
  std::vector<std::uint16_t> gelu_table_;
  /// rope_freqs, one factor per frequency of the full-attention head.
  std::vector<float> rope_factors_;

  // Batch scratch, resized per Forward.
  std::vector<float> x_, h_, q_, k_, v_, attn_, o_, attn_out_, m_, up_, gate_,
      act_, dense_, router_, probs_, moe_in_, moe_sum_, ex_gu_, ex_act_,
      ex_out_, f_, logits_tmp_;
  std::vector<std::uint32_t> sel_;
  std::vector<float> sel_w_;
};

}  // namespace superroc::models::gemma4

#endif  // SUPERROC_MODELS_GEMMA4_REFERENCE_HPP_
