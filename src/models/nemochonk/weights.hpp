#ifndef SUPERROC_MODELS_NEMOCHONK_WEIGHTS_HPP_
#define SUPERROC_MODELS_NEMOCHONK_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/nemochonk/config.hpp"

namespace superroc::models::nemochonk {

/// Non-owning view of one GGUF tensor. `cols` x `rows` follows the GGUF
/// convention: cols (ne[0]) is the contiguous reduction dimension, rows
/// (ne[1]) the output dimension, and `experts` (ne[2]) stacks whole
/// matrices.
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

/// The kernels a layer's routed experts run on. This family's own expert
/// kernels read MXFP4 blocks and nothing else; the expert path that the
/// families share serves the other formats. ROCmFP4 experts have no kernels.
enum class ExpertPath { kRefused, kOwnKernels, kShared };
[[nodiscard]] ExpertPath ExpertPathFor(core::GgmlType up,
                                       core::GgmlType down) noexcept;
/// The formats behind kOwnKernels and kShared, for the texts of a refusal.
inline constexpr const char kExpertTypesText[] =
    "experts run as MXFP4, NVFP4, Q8_0, Q4_K, Q5_K, Q6_K, Q4_0, Q4_1, Q5_0, "
    "Q5_1, IQ4_NL or IQ4_XS, not as ROCmFP4";

/// A 1-D F32 parameter: norm gains, the router bias, the decay vector.
struct VectorRef {
  TensorRef tensor;
  [[nodiscard]] bool empty() const noexcept { return tensor.empty(); }
};

/// The three residual streams' three selectors, per site.
struct StreamWeights {
  VectorRef read;   ///< [streams]
  VectorRef write;  ///< [streams]
  TensorRef mix;    ///< [streams x streams], F32
};

/// The GDP (linear-attention) mixer of one block.
struct GdpWeights {
  TensorRef attn_q;       ///< [hidden -> heads * key_dim]
  TensorRef attn_k;       ///< [hidden -> sub_steps * heads * key_dim]
  TensorRef attn_v;       ///< [hidden -> sub_steps * heads * value_dim]
  TensorRef ssm_conv1d;   ///< [kernel x (q + k + v channels)], F32
  VectorRef ssm_a;        ///< [heads], the log decay
  VectorRef ssm_dt;       ///< [heads], the softplus bias
  TensorRef ssm_alpha;    ///< [hidden -> heads]
  TensorRef ssm_beta;     ///< [hidden -> sub_steps * heads]
  TensorRef attn_gate;    ///< [hidden -> heads * value_dim]
  TensorRef attn_output;  ///< [heads * value_dim -> hidden]
  VectorRef ssm_norm;     ///< [heads * value_dim], F32
};

/// The DSA (sparse-attention) mixer of one block, with its indexer.
struct DsaWeights {
  TensorRef attn_q;       ///< [hidden -> heads * key_length]
  TensorRef attn_k;       ///< [hidden -> key_length]
  TensorRef attn_v;       ///< [hidden -> value_length]
  TensorRef attn_output;  ///< [heads * value_length -> hidden]

  TensorRef indexer_attn_k;       ///< [hidden -> indexer.key_length]
  TensorRef indexer_attn_q_b;     ///< [hidden -> indexer heads * key length]
  TensorRef indexer_proj;         ///< [hidden -> indexer heads], F32
  VectorRef indexer_q_norm;       ///< [hidden], F32
  VectorRef indexer_q_norm_bias;  ///< [hidden], F32
  VectorRef indexer_k_norm;       ///< [indexer.key_length], F32
  VectorRef indexer_k_norm_bias;  ///< [indexer.key_length], F32
};

/// The feed-forward branch of one block: the dense squared-ReLU branch, the
/// latent mixture of experts, or neither.
struct FfnWeights {
  VectorRef ffn_norm;          ///< [hidden], F32
  VectorRef ffn_pre_exp_norm;  ///< [hidden], F32; MoE only
  TensorRef ffn_up;            ///< [hidden -> ff]
  TensorRef ffn_down;          ///< [ff -> hidden]
  TensorRef ffn_up_exps;       ///< [latent -> expert_ff] x experts
  TensorRef ffn_down_exps;     ///< [expert_ff -> latent] x experts
  TensorRef ffn_up_shexp;      ///< [hidden -> shared_ff]
  TensorRef ffn_down_shexp;    ///< [shared_ff -> hidden]
  TensorRef ffn_gate_inp;      ///< [hidden -> experts], F32
  VectorRef exp_probs_b;       ///< [experts], F32
  TensorRef ffn_latent_down;   ///< [hidden -> latent]
  TensorRef ffn_latent_up;     ///< [latent -> hidden]
  VectorRef ffn_routed_norm;   ///< [latent], F32
};

/// Weights of one block. A trunk block has the attention streams and the
/// FFN streams; the trailing MTP block has neither and carries the next-token
/// projections instead.
struct LayerWeights {
  bool mtp{false};
  NemoChonkMixerKind mixer{NemoChonkMixerKind::kGdp};
  NemoChonkFfnKind ffn{NemoChonkFfnKind::kNone};

  VectorRef attn_norm;  ///< [hidden], F32
  StreamWeights attn_hc;
  GdpWeights gdp;
  DsaWeights dsa;

  StreamWeights ffn_hc;
  VectorRef hc_moe_read;  ///< [streams], F32; MoE blocks only
  FfnWeights mlp;

  // The MTP block only.
  VectorRef nextn_enorm;             ///< [hidden], F32
  VectorRef nextn_hnorm;             ///< [hidden], F32
  VectorRef nextn_shared_head_norm;  ///< [hidden], F32
  TensorRef nextn_eh_proj;           ///< [2 * hidden -> hidden]
};

/// The trunk artifact.
struct Weights {
  NemoChonkConfig config;
  TensorRef token_embd;  ///< [hidden -> vocab]
  TensorRef output;      ///< [hidden -> vocab], untied
  VectorRef output_norm;
  VectorRef hc_head_read;  ///< [streams]
  std::vector<LayerWeights> layers;
  /// Tensors bound by Bind(): every tensor of the file, or Bind fails.
  std::uint64_t bound_tensors{0};

  /// Binds and validates the artifact against `config`. Every tensor is
  /// checked for presence, exact shape and a supported storage type; the
  /// payloads stay mapped. Fails closed when a tensor is missing, has
  /// another shape, or the file holds a tensor the graph does not bind. The
  /// tensor's name is in every message.
  [[nodiscard]] static std::optional<Weights> Bind(
      const core::GgufReader& reader, const NemoChonkConfig& config,
      std::string* error_msg = nullptr);
};

/// The message Bind fails with for `ref`'s row geometry (a quantized row
/// whose width is not block aligned), or empty when it binds.
[[nodiscard]] std::string RowAlignmentErrorOf(const TensorRef& ref);

}  // namespace superroc::models::nemochonk

#endif  // SUPERROC_MODELS_NEMOCHONK_WEIGHTS_HPP_
