#ifndef SUPERROC_MODELS_NEMOCHONK_CONFIG_HPP_
#define SUPERROC_MODELS_NEMOCHONK_CONFIG_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"

namespace superroc::models::nemochonk {

/// The mixer of one block. The kind is derived from the tensors the block
/// carries, never from a stride: every block has exactly one of the two.
enum class NemoChonkMixerKind : std::uint8_t {
  /// Gated delta-product linear attention: `ssm_conv1d` present.
  kGdp,
  /// Sparse attention with its indexer: `indexer.attn_k` present.
  kDsa,
};

/// The feed-forward branch of one block.
enum class NemoChonkFfnKind : std::uint8_t {
  /// No feed-forward branch after the mixer.
  kNone,
  /// Dense squared-ReLU branch: `ffn_up` / `ffn_down` present.
  kDense,
  /// Latent mixture of experts: `ffn_up_exps` present.
  kMoe,
};

/// One block's derived kinds.
struct NemoChonkLayer {
  NemoChonkMixerKind mixer{NemoChonkMixerKind::kGdp};
  NemoChonkFfnKind ffn{NemoChonkFfnKind::kNone};
};

/// Architecture parameters of a `nemochonk` GGUF artifact.
///
/// Every value is read from the file; nothing is defaulted from another
/// model. `ParseNemoChonkConfig` fails closed: any missing or malformed key,
/// a wrong `general.architecture`, a value outside the ranges the graph was
/// written for, or a block whose tensor set is inconsistent leaves the
/// config unset and fills `error_msg` with the GGUF key (or tensor name).
///
/// Block `b` of 0..block_count-1 is one trunk layer, except the trailing
/// `nextn_predict_layers` blocks, which are the MTP blocks (no residual
/// streams). The per-block mixer and feed-forward kinds are derived from
/// tensor presence: `ssm_conv1d` = GDP, `indexer.attn_k` = DSA;
/// `ffn_up` = dense, `ffn_up_exps` = mixture of experts, neither = no FFN.
struct NemoChonkConfig {
  std::uint32_t block_count{0};        ///< 41: trunk blocks plus MTP.
  std::uint32_t trunk_block_count{0};  ///< block_count - nextn_predict_layers.
  std::uint32_t context_length{0};     ///< 1048576.
  std::uint32_t hidden_size{0};        ///< embedding_length, 3072.
  std::uint32_t vocab_size{0};         ///< 262144, tied to the tokenizer.

  // Attention (the DSA blocks; the GDP blocks use the widths below).
  std::uint32_t num_heads{0};    ///< attention.head_count, 16.
  std::uint32_t key_length{0};   ///< attention.key_length, 256.
  std::uint32_t value_length{0};  ///< attention.value_length, 256.
  /// Recorded only: the graph has no rotary embedding (DSA attention is
  /// NoPE), so nothing applies this key.
  float rope_freq_base{0.0F};  ///< rope.freq_base, 10000.
  float rms_eps{0.0F};         ///< layer_norm_rms_epsilon, 1e-5.
  float layer_norm_eps{0.0F};  ///< layer_norm_epsilon, 1e-6 (indexer, MTP).

  // MTP.
  std::uint32_t nextn_predict_layers{0};  ///< 1.

  // Mixture of experts.
  std::uint32_t expert_count{0};            ///< 512.
  std::uint32_t expert_used_count{0};       ///< 10.
  std::uint32_t expert_shared_count{0};     ///< 1 (the shared expert).
  std::uint32_t expert_gating_func{0};      ///< 2 = sigmoid.
  bool expert_weights_norm{false};          ///< true.
  float expert_weights_scale{1.0F};         ///< 3.16.
  std::uint32_t moe_latent_size{0};         ///< 768.
  std::string router_bias_space;            ///< "score".

  // Sparse-attention indexer.
  std::uint32_t indexer_heads{0};       ///< 4.
  std::uint32_t indexer_key_length{0};  ///< 128.
  std::uint32_t indexer_top_k{0};       ///< 2048.

  // Gated delta-product attention.
  std::uint32_t ssm_conv_kernel{0};     ///< 4: taps of the depthwise conv.
  std::uint32_t ssm_group_count{0};     ///< 24: query heads.
  std::uint32_t ssm_state_size{0};      ///< 128: the state's key dim.
  std::uint32_t ssm_time_step_rank{0};  ///< 24: width of ssm_alpha/beta.
  std::uint32_t ssm_inner_size{0};      ///< 1536: the value dim total.

  /// Residual streams (`hyper_connection.count`), 3.
  std::uint32_t hyper_connection_count{0};

  // Tokenizer ids (`tokenizer.ggml.*`).
  std::uint32_t bos_token_id{0};    ///< 1.
  std::uint32_t eos_token_id{0};    ///< 2.
  std::uint32_t unk_token_id{0};    ///< 0.
  std::uint32_t pad_token_id{0};    ///< 11.
  bool add_bos_token{false};        ///< true.
  bool add_eos_token{true};         ///< false.

  /// Per-block `feed_forward_length` (0 on blocks without a dense FFN).
  std::vector<std::uint32_t> feed_forward_lengths;
  /// Per-block `attention.head_count_kv` (0 on GDP blocks, 1 on DSA).
  std::vector<std::uint32_t> head_count_kv;
  /// Per-block `expert_feed_forward_length` (0 on blocks without MoE).
  std::vector<std::uint32_t> expert_feed_forward_lengths;
  /// block_count entries, the two derived kinds per block.
  std::vector<NemoChonkLayer> layers;

  /// Number of GGUF keys the parse read (the config report).
  std::uint32_t key_count{0};

  /// A trailing block, the one written without residual streams.
  [[nodiscard]] bool IsMtp(std::uint32_t block) const noexcept {
    return block >= trunk_block_count && block < layers.size();
  }
  /// The block's kinds, or nullptr when the index is out of range.
  [[nodiscard]] const NemoChonkLayer* Layer(
      std::uint32_t block) const noexcept {
    return block < layers.size() ? &layers[block] : nullptr;
  }
  [[nodiscard]] bool IsGdp(std::uint32_t block) const noexcept {
    const NemoChonkLayer* layer = Layer(block);
    return layer != nullptr && layer->mixer == NemoChonkMixerKind::kGdp;
  }
  [[nodiscard]] bool IsDsa(std::uint32_t block) const noexcept {
    const NemoChonkLayer* layer = Layer(block);
    return layer != nullptr && layer->mixer == NemoChonkMixerKind::kDsa;
  }
  [[nodiscard]] bool HasFfn(std::uint32_t block) const noexcept {
    const NemoChonkLayer* layer = Layer(block);
    return layer != nullptr && layer->ffn != NemoChonkFfnKind::kNone;
  }
  [[nodiscard]] bool IsMoe(std::uint32_t block) const noexcept {
    const NemoChonkLayer* layer = Layer(block);
    return layer != nullptr && layer->ffn == NemoChonkFfnKind::kMoe;
  }
};

/// Reads and validates the `nemochonk.*` metadata, the tokenizer ids and the
/// per-block kinds derived from tensor presence.
[[nodiscard]] std::optional<NemoChonkConfig> ParseNemoChonkConfig(
    const core::GgufReader& reader, std::string* error_msg = nullptr);

}  // namespace superroc::models::nemochonk

#endif  // SUPERROC_MODELS_NEMOCHONK_CONFIG_HPP_
