#ifndef SUPERROC_MODELS_RAON1_CONFIG_HPP_
#define SUPERROC_MODELS_RAON1_CONFIG_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"

namespace superroc::models::raon1 {

/// Architecture parameters of a `raon1` GGUF artifact (Raon-1 mini).
///
/// Every value is read from the file; nothing is defaulted from another
/// model. `FromGguf` fails closed: any missing or malformed key, a wrong
/// `general.architecture`, or a value outside the ranges the graph was
/// written for leaves the config unset and fills `error_msg`.
///
/// The layer map is `attention.head_count_kv`, one entry per block: 0 marks
/// an RDA (recurrent delta-attention) block, 1 a gated-MLA block. It is read
/// verbatim rather than inferred from a stride.
struct Config {
  std::uint32_t block_count{0};     ///< 25.
  std::uint32_t hidden_size{0};     ///< embedding_length, 2560.
  std::uint32_t vocab_size{0};      ///< 259840.
  std::uint32_t context_length{0};  ///< 262144.
  std::uint32_t feed_forward_length{
      0};                       ///< Dense FFN of the lead block, 12032.
  std::uint32_t num_heads{0};   ///< 40; RDA and MLA share the count.
  float rms_eps{0.0F};          ///< 1e-5, every RMSNorm but the latent ones.
  float latent_norm_eps{0.0F};  ///< 1e-6, the MLA q_a / kv_a norms.

  // RDA (linear attention) blocks.
  std::uint32_t ssm_conv_kernel{0};     ///< 4.
  std::uint32_t ssm_time_step_rank{0};  ///< 128, the width of ssm_f_a.
  std::uint32_t kda_head_dim{0};        ///< 128; state key and value dim.
  float kda_gate_lower_bound{0.0F};     ///< -5; must be negative.

  // Gated MLA blocks.
  std::uint32_t q_lora_rank{0};   ///< 576.
  std::uint32_t kv_lora_rank{0};  ///< 512.
  std::uint32_t key_length_mla{
      0};  ///< 192 = 128 absorbed + 64 raw "rope" dims.
  std::uint32_t value_length_mla{0};  ///< 128.
  std::uint32_t rotary_dim{0};        ///< 64, never rotated (NoPE).

  // Hyper-connections (the 4-stream residual).
  std::uint32_t hc_count{0};  ///< 4 streams.
  float hc_eps{0.0F};         ///< 1e-5, the selector RMS epsilon.
  float hc_magnitude{0.0F};   ///< 2.0, the post-gate scale.

  // SiTU activation.
  float situ_beta{0.0F};         ///< 4.0.
  float situ_linear_beta{0.0F};  ///< 25.0.

  // Mixture of experts.
  std::uint32_t expert_count{0};               ///< 128.
  std::uint32_t expert_used_count{0};          ///< 6.
  std::uint32_t expert_gating_func{0};         ///< 2 = sigmoid.
  bool expert_weights_norm{false};             ///< true.
  float expert_weights_scale{1.0F};            ///< 1.0.
  std::uint32_t expert_ffn_length{0};          ///< 1088, per expert.
  std::uint32_t expert_shared_count{0};        ///< 1.
  std::uint32_t leading_dense_block_count{0};  ///< 1 (block 0 is dense).
  /// Hard-coded by the reference engine: selected scores are divided by
  /// sum(scores) + 1e-20.
  static constexpr float kExpertWeightsNormEps = 1e-20F;

  /// Per-block `attention.head_count_kv`. Drives IsMla().
  std::vector<std::uint32_t> head_count_kv;

  /// Reasoning-effort metadata (`raon1.reasoning_effort.*`). Read and
  /// validated so a malformed file fails closed, but nothing applies them:
  /// the reference engine runs unsteered and the insertion point of the
  /// steering tensors is not known here.
  std::vector<std::uint32_t> reasoning_effort_layers;
  std::vector<std::string> reasoning_effort_names;
  std::vector<float> reasoning_effort_alpha;
  std::string reasoning_effort_default;

  /// Number of `raon1.*` keys FromGguf read (the config report).
  std::uint32_t key_count{0};

  [[nodiscard]] std::uint32_t KdaInnerSize() const noexcept {
    return num_heads * kda_head_dim;
  }
  /// Key part of the MLA query head that is absorbed into the latent.
  [[nodiscard]] std::uint32_t MlaQkNopeDim() const noexcept {
    return key_length_mla - rotary_dim;
  }
  /// Output width of attn_kv_a_mqa: the compressed latent plus the raw
  /// extra dims.
  [[nodiscard]] std::uint32_t MlaKvAOutDim() const noexcept {
    return kv_lora_rank + rotary_dim;
  }
  [[nodiscard]] std::uint32_t MlaQOutDim() const noexcept {
    return num_heads * key_length_mla;
  }
  [[nodiscard]] std::uint32_t MlaOutDim() const noexcept {
    return num_heads * value_length_mla;
  }
  /// Selector width per hyper-connection site: pre + post + the (n-1)^2
  /// Helmert coordinates of the combination matrix.
  [[nodiscard]] std::uint32_t HcMixDim() const noexcept {
    return 2 * hc_count + (hc_count - 1) * (hc_count - 1);
  }
  /// Width of the shared expert: expert_ffn_length * expert_shared_count.
  [[nodiscard]] std::uint32_t SharedFfnLength() const noexcept {
    return expert_ffn_length * expert_shared_count;
  }
  /// A block is gated MLA when its head_count_kv entry is non-zero.
  [[nodiscard]] bool IsMla(std::uint32_t block) const noexcept {
    return block < head_count_kv.size() && head_count_kv[block] != 0;
  }

  /// Reads and validates the `raon1.*` metadata. Fails closed on any
  /// missing required key, on a wrong architecture, and on any value the
  /// graph was not written for.
  [[nodiscard]] static std::optional<Config> FromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr);
};

}  // namespace superroc::models::raon1

#endif  // SUPERROC_MODELS_RAON1_CONFIG_HPP_
