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

/// Weight classes whose activation rounding can be chosen separately.
enum class WeightClass : std::uint8_t {
  kAttention = 0,  ///< q, k, v, o projections
  kDense = 1,      ///< the dense GELU branch (gate, up, down)
  kExperts = 2,    ///< routed experts (gate|up, down)
  kHead = 3,       ///< the tied output head
  kRouter = 4,     ///< the F32 router: never rounded
};
inline constexpr std::size_t kWeightClassCount = 5;

/// How an activation row is rounded before it multiplies a weight.
enum class ActivationRounding : std::uint8_t {
  kNone,    ///< f32 as computed
  kHalf,    ///< every element rounded to half precision
  kEngine,  ///< the reference engine's conversion for the weight type
  /// This engine's GPU integer paths (ggml Q8_1 blocks): per 32 values the
  /// signed value of largest magnitude sets d = max / 127 (f32, not rounded),
  /// q = roundf(x * (1 / d)), value d * q.
  kQ8_1,
};

struct ReferenceOptions {
  /// The preset: kEngineMatch sets every class to kEngine and the half GELU
  /// table on; kFloat sets every class to kNone and the exact GELU. A call
  /// to ApplyPreset() fills `activation` and `gelu_half_table` from it.
  Numerics numerics{Numerics::kEngineMatch};
  /// Per weight class (index WeightClass), after ApplyPreset() or set by hand.
  ActivationRounding activation[kWeightClassCount]{
      ActivationRounding::kEngine, ActivationRounding::kEngine,
      ActivationRounding::kEngine, ActivationRounding::kEngine,
      ActivationRounding::kNone};
  /// The reference engine's half-precision GELU table (else the exact tanh
  /// formula in f32).
  bool gelu_half_table{true};
  void ApplyPreset() {
    const bool engine = numerics == Numerics::kEngineMatch;
    for (std::size_t i = 0; i < kWeightClassCount; ++i) {
      activation[i] =
          engine && i != static_cast<std::size_t>(WeightClass::kRouter)
              ? ActivationRounding::kEngine
              : ActivationRounding::kNone;
    }
    gelu_half_table = engine;
  }
  /// Store the K and V history as the engine's session state does (CONTRACT
  /// 2): sliding K and V rounded to F16; a full block keeps V-hat rounded to
  /// F16 and forms K = rope(V-hat * k_norm) from the stored row.
  bool kv_half{false};
  /// Positions the KV history can hold.
  std::uint32_t max_context{4096};
  /// 1 (the model): the routing weight is multiplied by ffn_down_exps.scale
  /// once, then the expert output by that weight. 2 reproduces a reference
  /// engine revision that multiplies the expert output by the scale twice.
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
                             std::string* error_msg = nullptr) {
    return Forward(tokens, all_logits ? 0 : tokens.size() - 1, logits,
                   error_msg);
  }
  /// The same, with logits for the batch rows first_logit_row .. n - 1 only.
  [[nodiscard]] bool Forward(std::span<const std::int32_t> tokens,
                             std::size_t first_logit_row,
                             std::vector<float>& logits,
                             std::string* error_msg = nullptr);

  /// Keep each block's input rows of the next Forward calls (for the
  /// per-block GPU gate). Off by default.
  void SetCaptureBlockInputs(bool on) { capture_inputs_ = on; }
  /// Capture window: when `count` > 0 only rows [`from`, `from` + `count`)
  /// of each block input are kept (a long prompt's tail export). The
  /// default keeps every row of the batch.
  void SetCaptureWindow(std::uint32_t from, std::uint32_t count) {
    capture_from_ = from;
    capture_count_ = count;
  }
  /// Seed the K/V history of `block` at positions [`start`, `start` +
  /// `rows`) from `k`/`v` (an export's history slice for a tail replay).
  /// Positions must fit the history. Does not move Position().
  [[nodiscard]] bool SeedHistory(std::uint32_t block, std::uint32_t start,
                                 const float* k, const float* v,
                                 std::uint32_t rows);
  /// Continue the next Forward at `pos` (a tail replay over seeded history).
  void Seek(std::uint32_t pos) noexcept { position_ = pos; }
  /// Replace each block's input with `inputs`[b] (rows x hidden of the next
  /// Forward; an empty entry keeps the computed input): runs every block on
  /// another numerics' inputs (the per-block gate's floor). nullptr = off.
  void SetReplayBlockInputs(const std::vector<std::vector<float>>* inputs) {
    replay_inputs_ = inputs;
  }
  /// Input rows [n][hidden] of block `b` of the last Forward (empty unless
  /// capture is on).
  [[nodiscard]] const std::vector<float>& BlockInput(std::uint32_t b) const {
    return block_inputs_[b];
  }
  /// K and V history of block `b`, f32 [position][kv heads][head dim], valid
  /// for positions 0 .. Position() - 1. On full blocks K is the roped,
  /// normed key and V the weightless-normed projection (V-hat).
  [[nodiscard]] const float* KHistory(std::uint32_t b) const {
    return cache_[b].k.data();
  }
  [[nodiscard]] const float* VHistory(std::uint32_t b) const {
    return cache_[b].v.data();
  }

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

  void MatMul(const TensorRef& t, WeightClass cls, std::uint64_t expert,
              const float* x, std::size_t n, float* y) const;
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
  bool capture_inputs_{false};
  std::uint32_t capture_from_{0};
  std::uint32_t capture_count_{0};
  const std::vector<std::vector<float>>* replay_inputs_{nullptr};
  std::vector<std::vector<float>> block_inputs_;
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
