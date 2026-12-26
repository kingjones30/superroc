// mtp.hpp — the gemma4 drafter (`gemma4-assistant` GGUF): config, weight
// binding and a CPU reference of one draft step.
//
// The drafter has no K/V of its own. Each of its 4 blocks attends over the
// TARGET's stored keys and values: its sliding blocks read the target's last
// sliding block (28), its full block the target's last full block (29). A
// draft step at query position p (the position of the token it is fed, which
// is not yet in the target's state) reads the target keys of positions
// max(0, p - window + 1) .. p - 1 (sliding) or 0 .. p - 1 (full). Every
// step of one draft chain uses the same position p.
//
// One step: x = pre_projection(concat(target_embd[token] * sqrt(H_target),
// h_in)); 4 blocks of (RMS norm, q projection, per-head q RMS norm with
// weight, NEOX RoPE at p, attention with scale 1.0 over the target's K/V,
// output projection, post-attention norm, residual, the GELU-tanh gated FFN
// with its sandwich norms, residual, x layer output scale); n = output_norm
// RMS norm; logits = tied head (token_embd) . n, no soft cap; h_out =
// post_projection(n). h_in of the first step of a chain is the target's
// hidden state of the last committed row before its output norm; later
// steps take the previous step's h_out.

#ifndef SUPERROC_MODELS_GEMMA4_MTP_HPP_
#define SUPERROC_MODELS_GEMMA4_MTP_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/gemma4/weights.hpp"

namespace superroc::models::gemma4 {

/// First target-key index a sliding draft step at `pos` reads.
[[nodiscard]] std::uint32_t DrafterSlidingLo(std::uint32_t pos,
                                             std::uint32_t window);

/// The vocabulary rows worth scoring in a draft step, sorted: 32,768 of
/// Gemma 4's 262,144, the ones that cover 99.8 % of prose, code and other
/// languages (hip/gemma4_head_rows.inc). The head is most of what a draft
/// step reads. Empty for any other vocabulary size.
[[nodiscard]] std::vector<std::int32_t> DraftHeadRows(std::uint32_t vocab_size);

/// `gemma4-assistant.*` metadata. Fails closed like Config::FromGguf.
struct MtpConfig {
  std::uint32_t block_count{0};               ///< 4
  std::uint32_t hidden_size{0};               ///< embedding_length, 1024
  std::uint32_t target_hidden_size{0};        ///< embedding_length_out, 2816
  std::uint32_t feed_forward_length{0};       ///< 8192
  std::uint32_t num_heads{0};                 ///< 16
  std::uint32_t sliding_window{0};            ///< 1024
  std::uint32_t key_length{0};                ///< 512 (full block)
  std::uint32_t key_length_swa{0};            ///< 256 (sliding blocks)
  std::uint32_t rope_dimension_count{0};      ///< 512
  std::uint32_t rope_dimension_count_swa{0};  ///< 256
  float rope_freq_base{0.0F};                 ///< 1e6
  float rope_freq_base_swa{0.0F};             ///< 1e4
  float rms_eps{0.0F};                        ///< 1e-6
  std::uint32_t vocab_size{0};                ///< token_embd rows, 262144
  std::vector<std::uint32_t> head_count_kv;   ///< 8, 8, 8, 2
  std::vector<std::uint8_t> sliding_window_pattern;  ///< 1, 1, 1, 0

  [[nodiscard]] bool IsSliding(std::uint32_t b) const noexcept {
    return b < sliding_window_pattern.size() && sliding_window_pattern[b] != 0;
  }
  [[nodiscard]] std::uint32_t HeadDim(std::uint32_t b) const noexcept {
    return IsSliding(b) ? key_length_swa : key_length;
  }

  [[nodiscard]] static std::optional<MtpConfig> FromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr);
};

struct MtpLayerWeights {
  bool sliding{true};
  VectorRef attn_norm;            ///< [hidden]
  TensorRef attn_q;               ///< [hidden -> heads * head_dim]
  VectorRef attn_q_norm;          ///< [head_dim]
  TensorRef attn_output;          ///< [heads * head_dim -> hidden]
  VectorRef post_attention_norm;  ///< [hidden]
  VectorRef ffn_norm;             ///< [hidden]
  TensorRef ffn_gate;             ///< [hidden -> ff]
  TensorRef ffn_up;               ///< [hidden -> ff]
  TensorRef ffn_down;             ///< [ff -> hidden]
  VectorRef post_ffw_norm;        ///< [hidden]
  VectorRef layer_output_scale;   ///< [1]
};

struct MtpWeights {
  MtpConfig config;
  TensorRef token_embd;       ///< [hidden -> vocab], the tied head
  VectorRef output_norm;      ///< [hidden]
  VectorRef rope_freqs;       ///< [full rope dim / 2]
  TensorRef pre_projection;   ///< [2 * target hidden -> hidden]
  TensorRef post_projection;  ///< [hidden -> target hidden]
  std::vector<MtpLayerWeights> layers;

  /// Binds every tensor of the file with its exact shape; fails closed on a
  /// missing tensor, another shape, an unsupported type or an unbound tensor.
  [[nodiscard]] static std::optional<MtpWeights> Bind(
      const core::GgufReader& reader, const MtpConfig& config,
      std::string* error_msg = nullptr);
};

/// One target block's stored keys and values, f32 [position][kv head][head
/// dim] (the CPU reference's history layout; K already normed and roped).
struct MtpTargetKv {
  const float* k{nullptr};
  const float* v{nullptr};
  std::uint32_t kv_heads{0};
  std::uint32_t head_dim{0};
};

struct MtpOptions {
  /// Round every matrix product's activation row to Q8_1 blocks (the GPU's
  /// integer GEMV paths); otherwise f32 as computed.
  bool q8_1_activations{false};
};

/// CPU reference of one draft step. Every weight is decoded to f32 once at
/// construction (about 1.8 GB); dot products accumulate in double with each
/// product rounded to f32, norms and softmax as the target's CPU reference.
class MtpReference {
public:
  /// `target_embd` is the target's token embedding ([target hidden ->
  /// vocab]); its rows are scaled by sqrt(target hidden).
  MtpReference(const MtpWeights& weights, const TensorRef& target_embd,
               MtpOptions options);

  /// One draft step at query position `pos` (>= 1) fed `token` and `h_in`
  /// (target hidden floats). `swa` is the target's last sliding block,
  /// `full` its last full block, both valid for positions 0 .. pos - 1.
  /// Writes the vocabulary logits and h_out (target hidden floats).
  [[nodiscard]] bool Step(std::int32_t token, const float* h_in,
                          std::uint32_t pos, const MtpTargetKv& swa,
                          const MtpTargetKv& full, std::vector<float>& logits,
                          std::vector<float>& h_out,
                          std::string* error_msg = nullptr);

private:
  struct Mat {
    std::vector<float> w;  ///< [rows][cols]
    std::size_t rows{0};
    std::size_t cols{0};
  };
  struct Layer {
    bool sliding{true};
    std::uint32_t head_dim{0};
    std::vector<float> attn_norm, q_norm, post_attn_norm, ffn_norm,
        post_ffw_norm;
    float out_scale{1.0F};
    Mat q, o, gate, up, down;
  };

  void Apply(const Mat& m, const float* x, float* y) const;

  const MtpWeights& w_;
  const TensorRef target_embd_;
  MtpOptions opt_;
  Mat head_, pre_, post_;
  std::vector<float> output_norm_, rope_freqs_;
  std::vector<Layer> layers_;
};

}  // namespace superroc::models::gemma4

#endif  // SUPERROC_MODELS_GEMMA4_MTP_HPP_
