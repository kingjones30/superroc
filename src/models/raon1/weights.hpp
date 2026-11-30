#ifndef SUPERROC_MODELS_RAON1_WEIGHTS_HPP_
#define SUPERROC_MODELS_RAON1_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/raon1/config.hpp"

namespace superroc::models::raon1 {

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

/// A dense 1-D parameter (norm gains, biases, the selector base and scale,
/// the RDA `ssm_a` vector).
struct VectorRef {
  TensorRef tensor;
  [[nodiscard]] bool empty() const noexcept { return tensor.empty(); }
};

/// One hyper-connection site (attention or FFN).
struct HcWeights {
  TensorRef fn;     ///< [hc * hidden -> mix_dim], BF16
  VectorRef base;   ///< [mix_dim]
  VectorRef scale;  ///< [4]: alpha_pre, alpha_post, alpha_z, eta
};

/// RDA (linear attention) parameters of one block.
struct RdaWeights {
  TensorRef wq;  ///< [hidden -> inner]
  TensorRef wk;
  TensorRef wv;
  TensorRef
      conv_q;  ///< [conv_kernel, inner]: row c holds the taps of channel c
  TensorRef conv_k;
  TensorRef conv_v;
  TensorRef w_f_a;    ///< [hidden -> time_step_rank], BF16
  TensorRef w_f_b;    ///< [time_step_rank -> inner], BF16
  TensorRef w_beta;   ///< [hidden -> heads], BF16
  TensorRef w_rda;    ///< [hidden -> heads], BF16; the Raon write-gate offset
  VectorRef a;        ///< [heads]; ssm_a holds -exp(A_log)
  VectorRef dt_bias;  ///< [inner]
  TensorRef w_g;      ///< [hidden -> inner], the output-gate projection
  VectorRef o_norm;   ///< [head_dim]
  TensorRef wo;       ///< [inner -> hidden]
};

/// Gated MLA parameters of one block, in the absorbed form.
struct MlaWeights {
  TensorRef wq_a;       ///< [hidden -> q_lora_rank]
  VectorRef q_a_norm;   ///< [q_lora_rank]
  TensorRef wq_b;       ///< [q_lora_rank -> heads * key_length]
  TensorRef wkv_a_mqa;  ///< [hidden -> kv_lora_rank + rotary_dim]
  VectorRef kv_a_norm;  ///< [kv_lora_rank]
  TensorRef wk_b;       ///< [nope_dim, kv_lora_rank, heads]
  TensorRef wv_b;       ///< [kv_lora_rank, value_dim, heads]
  TensorRef wqkv_gate;  ///< [hidden -> heads * value_dim], per channel
  TensorRef wo;         ///< [heads * value_dim -> hidden]
};

/// A dense SiTU FFN: the lead block's FFN and the shared expert.
struct FfnWeights {
  TensorRef gate;  ///< [hidden -> ff]
  TensorRef up;    ///< [hidden -> ff]
  TensorRef down;  ///< [ff -> hidden]
};

/// Mixture-of-experts parameters of one block.
struct MoeWeights {
  TensorRef gate_inp;    ///< [hidden -> experts], F32
  VectorRef probs_bias;  ///< [experts], selection only
  TensorRef gate_exps;   ///< [hidden -> expert_ff] x experts
  TensorRef up_exps;     ///< [hidden -> expert_ff] x experts
  TensorRef down_exps;   ///< [expert_ff -> hidden] x experts
  FfnWeights shared;     ///< The shared expert, never routed.
};

struct LayerWeights {
  bool mla{false};
  VectorRef attn_norm;
  VectorRef ffn_norm;
  HcWeights hc_attn;
  HcWeights hc_ffn;
  RdaWeights rda;    ///< Valid when !mla.
  MlaWeights mla_w;  ///< Valid when mla.
  FfnWeights dense;  ///< Lead blocks only.
  MoeWeights moe;    ///< Every block past the lead.
  /// `ffn_effort_steer.weight` [hidden], present in some blocks. Bound so the
  /// artifact binds completely; never read (the reference engine applies
  /// nothing of it either).
  VectorRef effort_steer;
};

/// The trunk artifact: every block is executed.
struct ModelWeights {
  Config config;
  TensorRef token_embd;  ///< [hidden -> vocab]
  VectorRef output_norm;
  TensorRef output;  ///< [hidden -> vocab], untied
  std::vector<LayerWeights> layers;
  /// Tensors bound by Bind(): every tensor of the file, or Bind fails.
  std::uint64_t bound_tensors{0};

  /// Binds and validates the trunk. Every tensor is checked for presence,
  /// exact shape and a supported storage type; the payloads stay mapped.
  /// Fails closed when the file holds a tensor the graph does not bind.
  [[nodiscard]] static std::optional<ModelWeights> Bind(
      const core::GgufReader& reader, std::string* error_msg = nullptr);
};

}  // namespace superroc::models::raon1

#endif  // SUPERROC_MODELS_RAON1_WEIGHTS_HPP_
