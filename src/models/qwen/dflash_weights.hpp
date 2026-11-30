#ifndef SUPERROC_MODELS_QWEN_DFLASH_WEIGHTS_HPP_
#define SUPERROC_MODELS_QWEN_DFLASH_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/state.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace superroc::speculative {

/// Configuration for a DFlash-2 block-diffusion drafting model.
struct QwenDFlashConfig {
  /// Zero-based target layer outputs from which hidden representations are
  /// extracted.
  std::vector<std::uint32_t> target_layer_ids;

  /// Width of one extracted target layer's state, i.e. the second dimension
  /// of fc.weight before the draft hidden size. Qwen drafters read a target
  /// of the same width as the draft, so the GGUF omits the key; a target
  /// whose per-position state is wider (Raon-1-mini: 4 hyper-connection
  /// streams x 2560 = 10240) declares it as `dflash.target_hidden_size`.
  /// LoadFromGguf always fills it (the draft hidden size when absent).
  std::uint32_t target_hidden_size{0};

  /// Total diffusion block size, including the committed anchor token.
  std::uint32_t block_size{0};

  /// Diffusion mask token ID.
  tokenization::TokenId mask_token_id{0};

  /// Dynamic causal-convolution kernel width and channel grouping.
  std::uint32_t conv_kernel_size{0};
  std::uint32_t conv_group_size{0};

  /// Low-rank candidate selector topology.
  std::uint32_t selector_rank{0};
  std::uint32_t selector_top_k{0};

  /// Attention topology. DFlash-2 is non-causal inside the current block.
  std::uint32_t sliding_window{0};

  /// Number of transformer blocks in the draft model.
  std::uint32_t num_layers{0};

  /// DSpark (markov) sidecars omit the dflash2 selector codebooks and the
  /// per-layer dynamic convolutions. The 27B dflash2 path keeps both true.
  bool has_dynamic_conv{false};
  bool has_selector{false};
  bool has_confidence_head{false};
  bool sample_from_anchor{false};
  std::uint32_t markov_rank{0};

  /// Width of one encoder input row: one target-layer state per tap. Equal to
  /// `target_layer_ids.size() * hidden_size` for every Qwen drafter (their
  /// target state is as wide as the draft hidden size) and to
  /// `target_layer_ids.size() * target_hidden_size` when the key is present.
  [[nodiscard]] std::size_t EncoderInputWidth(
      std::size_t hidden_size) const noexcept {
    const std::size_t per_tap =
        target_hidden_size == 0 ? hidden_size : target_hidden_size;
    return target_layer_ids.size() * per_tap;
  }

  [[nodiscard]] std::size_t DynamicCoefficientCount(
      std::size_t hidden_size) const noexcept {
    if (!has_dynamic_conv || conv_group_size == 0) {
      return 0;
    }
    return static_cast<std::size_t>(2U) * conv_kernel_size *
           (hidden_size / conv_group_size);
  }
};

/// DFlash-2 transformer weights plus the layer-local dynamic convolutions.
struct QwenDFlashLayerWeights {
  models::QwenLayerWeights transformer;

  /// [hidden_size, conv_kernel_size, 2]
  models::QwenTensorRef attention_conv_base;
  models::QwenTensorRef ffn_conv_base;

  /// [hidden_size, 2 * conv_kernel_size * (hidden_size / conv_group_size)]
  models::QwenTensorRef attention_conv_projection;
  models::QwenTensorRef ffn_conv_projection;
};

/// Immutable weights for DFlash-2 models.
struct QwenDFlashWeights {
  core::ModelConfig config;
  QwenDFlashConfig dflash_config;

  // Feature fusion encoder: compresses multi-layer target hidden states
  models::QwenTensorRef
      fc_projection;  // [n_target_layers * target_hidden_size, hidden_size]
  models::QwenTensorRef fc_norm;  // [draft_hidden_size] RMSNorm

  // Shared / tied target embeddings and LM head
  models::QwenTensorRef token_embedding;
  models::QwenTensorRef output_norm;
  models::QwenTensorRef output;

  // Draft transformer decoder layers and layer-local dynamic convolutions.
  std::vector<QwenDFlashLayerWeights> layers;

  // DFlash-2 low-rank candidate path selector.
  models::QwenTensorRef selector_predecessor;  // [selector_rank, vocab_size]
  models::QwenTensorRef selector_successor;    // [selector_rank, vocab_size]
  models::QwenTensorRef selector_hidden;       // [hidden_size, selector_rank]

  // DSpark markov transition (present when has_selector is false).
  models::QwenTensorRef markov_w1;  // [markov_rank, vocab_size]
  models::QwenTensorRef markov_w2;  // [markov_rank, vocab_size]

  // DSpark confidence head: sigmoid(proj · [hidden ‖ markov_w1[prev]] + bias).
  models::QwenTensorRef conf_proj;       // [hidden + markov_rank]
  models::QwenTensorRef conf_proj_bias;  // [1]

  [[nodiscard]] static std::optional<QwenDFlashWeights> LoadFromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr);

  /// Binds the target's tied token embedding and LM head from the target GGUF.
  /// DFlash drafters carry no embedding or head of their own; every Qwen
  /// drafter reuses a resident Qwen target model, but a target of another
  /// architecture (Raon-1-mini) is only available as a GGUF. The caller
  /// uploads both matrices afterwards. Sizes are validated against this
  /// drafter's own hidden size and vocabulary.
  [[nodiscard]] bool BindSharedTargetTensors(const core::GgufReader& target,
                                             std::string* error_msg = nullptr);
};

}  // namespace superroc::speculative

#endif  // SUPERROC_MODELS_QWEN_DFLASH_WEIGHTS_HPP_
