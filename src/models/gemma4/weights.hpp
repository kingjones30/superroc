#ifndef SUPERROC_MODELS_GEMMA4_WEIGHTS_HPP_
#define SUPERROC_MODELS_GEMMA4_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/gemma4/config.hpp"

namespace superroc::models::gemma4 {

/// Non-owning view of one GGUF tensor. `cols` x `rows` follows the GGUF
/// convention: cols (ne[0]) is the contiguous reduction dimension, rows
/// (ne[1]) the output dimension, and `experts` (ne[2]) stacks whole matrices.
struct TensorRef {
  const void* data{nullptr};
  core::GgmlType type{core::GgmlType::kF32};
  std::uint64_t cols{0};
  std::uint64_t rows{1};
  std::uint64_t experts{1};
  std::string_view name;

  [[nodiscard]] bool empty() const noexcept { return data == nullptr; }
  [[nodiscard]] std::uint64_t ElementCount() const noexcept {
    return cols * rows * experts;
  }
  /// Encoded bytes of one row (`cols` elements) in this format.
  [[nodiscard]] std::size_t RowBytes() const noexcept;
  [[nodiscard]] std::size_t SizeBytes() const noexcept {
    return RowBytes() * static_cast<std::size_t>(rows) *
           static_cast<std::size_t>(experts);
  }
  /// Base address of one stacked expert matrix.
  [[nodiscard]] const std::uint8_t* Expert(std::uint64_t e) const noexcept {
    return static_cast<const std::uint8_t*>(data) +
           RowBytes() * static_cast<std::size_t>(rows) *
               static_cast<std::size_t>(e);
  }
};

/// A dense 1-D parameter stored as F32: norm gains, router and expert
/// scales, the per-layer output scale, the RoPE factors.
struct VectorRef {
  TensorRef tensor;
  [[nodiscard]] bool empty() const noexcept { return tensor.empty(); }
};

/// Weights of one block. Every block carries the sandwich norms and the
/// dense GELU-gated FFN; a routed-expert model adds the routed branch, a
/// dense model ends the FFN at post_ffw_norm. Only the attention differs
/// between sliding-window and full-attention layers.
struct LayerWeights {
  bool full{false};                ///< Full attention: K = V, no attn_v.
  std::uint32_t head_dim{0};       ///< 256 (sliding) or 512 (full).
  std::uint32_t head_count_kv{0};  ///< 8 (sliding) or 2 (full).

  // Attention.
  VectorRef attn_norm;            ///< [hidden]
  TensorRef attn_q;               ///< [hidden -> heads * head_dim]
  TensorRef attn_k;               ///< [hidden -> kv_heads * head_dim]
  TensorRef attn_v;               ///< [hidden -> kv_heads * head_dim]; sliding
                                  ///< layers only, empty on full layers
  VectorRef attn_q_norm;          ///< [head_dim]
  VectorRef attn_k_norm;          ///< [head_dim]
  TensorRef attn_output;          ///< [heads * head_dim -> hidden]
  VectorRef post_attention_norm;  ///< [hidden]

  // The dense FFN, the shared expert of the layer.
  VectorRef ffn_norm;       ///< [hidden]
  TensorRef ffn_gate;       ///< [hidden -> ff]
  TensorRef ffn_up;         ///< [hidden -> ff]
  TensorRef ffn_down;       ///< [ff -> hidden]
  VectorRef post_ffw_norm;  ///< [hidden]

  // The routed branch.
  VectorRef pre_ffw_norm_2;       ///< [hidden]
  VectorRef post_ffw_norm_1;      ///< [hidden]
  VectorRef post_ffw_norm_2;      ///< [hidden]
  TensorRef ffn_gate_inp;         ///< [hidden -> experts], the router
  VectorRef ffn_gate_inp_scale;   ///< [hidden]
  TensorRef ffn_gate_up_exps;     ///< [hidden -> 2 * expert_ff] x experts
  TensorRef ffn_down_exps;        ///< [expert_ff -> hidden] x experts
  VectorRef ffn_down_exps_scale;  ///< [experts]

  VectorRef layer_output_scale;  ///< [1]
};

/// The trunk artifact: every block is executed, the LM head is the tied
/// token embedding.
struct Weights {
  Config config;
  TensorRef token_embd;   ///< [hidden -> vocab], also the LM head
  VectorRef output_norm;  ///< [hidden]
  VectorRef rope_freqs;   ///< [full rope dim / 2]: one factor per frequency
  std::vector<LayerWeights> layers;
  /// Tensors bound by Bind(): every tensor of the file, or Bind fails.
  std::uint64_t bound_tensors{0};

  /// Binds and validates the trunk against `config`. Every tensor is checked
  /// for presence, exact shape and a supported storage type; the payloads
  /// stay mapped. Fails closed when a tensor is missing, has another shape,
  /// a full layer carries attn_v, or the file holds a tensor the graph does
  /// not bind. The tensor's name is in every message.
  [[nodiscard]] static std::optional<Weights> Bind(
      const core::GgufReader& reader, const Config& config,
      std::string* error_msg = nullptr);
};

/// The message Weights::Bind fails with for `ref`'s row geometry (a
/// quantized row whose width is not block aligned), or empty when it binds.
[[nodiscard]] std::string RowAlignmentErrorOf(const TensorRef& ref);

/// First pass over the trunk bind: runs the same binder code in plan mode
/// and returns the tensors a real bind would refuse for their type, each
/// with the type the engine takes instead. Empty for files that bind as
/// they are. No load-path hook yet: the engine still binds directly.
[[nodiscard]] std::vector<core::GgufReader::TensorConversion> PlanConversions(
    const core::GgufReader& reader, const Config& config);

}  // namespace superroc::models::gemma4

#endif  // SUPERROC_MODELS_GEMMA4_WEIGHTS_HPP_
