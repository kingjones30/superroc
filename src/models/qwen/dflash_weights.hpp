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

  /// `dflash.target_layers` exactly as stored. Every stored id N names the
  /// target hidden state N in the trainer's numbering (0 = the embedding
  /// row). A list that contains 0 is already in capture-id numbering and is
  /// kept as written in both vectors. Any other selector list is rewritten
  /// N to N - 1 into `target_layer_ids` (that layer's output). A target whose
  /// capture id N already means the stored state copies the stored ids back
  /// over that rewrite when it binds.
  std::vector<std::uint32_t> stored_target_layer_ids;

  /// Width of one extracted target layer's state, i.e. the second dimension
  /// of fc.weight before the draft hidden size. Qwen drafters read a target
  /// of the same width as the draft, so the GGUF omits the key; a target
  /// whose per-position state is wider (Raon-1-mini: 4 hyper-connection
  /// streams x 2560 = 10240) declares it as `dflash.target_hidden_size`.
  /// LoadFromGguf always fills it (the draft hidden size when absent).
  std::uint32_t target_hidden_size{0};

  bool causal{false};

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

  /// Selector score cap: a positive value bounds each candidate's corrected
  /// score s (draft logit plus low-rank transition) as cap * tanh(s / cap)
  /// before the sampled draw (`dflash.final_logit_softcapping` with
  /// `dflash.selector_softcap_after_correction`). The cap is monotone, so the
  /// greedy choice and the candidate list are the same with or without it.
  float selector_softcap{0.0F};
  /// The file asks for the cap BEFORE the transition correction, which would
  /// change the greedy choice. No target cap path implements it; targets that
  /// need the trainer's selector (Inkling 2) refuse such a file, the others
  /// keep running uncapped as before.
  bool softcap_before_correction{false};

  /// Attention topology. DFlash-2 is non-causal inside the current block.
  std::uint32_t sliding_window{0};
  /// False when `dflash.attention.sliding_window_pattern` turns the window
  /// off for some layer; the executor windows every layer alike.
  bool every_layer_windowed{true};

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
  /// Optional F32 [hidden] RMSNorm applied to every embedded block row (the
  /// anchor and the masks). Present when the target normalizes its token
  /// embedding (Inkling 2); the drafter file then carries the target's copy.
  models::QwenTensorRef embedding_norm;
  models::QwenTensorRef output_norm;
  models::QwenTensorRef output;
  /// Draft-only low-precision copy of `output` for the shortlist head route
  /// (built at load from a Q8_0 head when SUPERROC_DFLASH_SHORTLIST is on;
  /// empty otherwise). It only ranks rows: shortlisted candidates are
  /// rescored against `output` before any probability is formed.
  models::QwenTensorRef output_shortlist;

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
      const core::GgufReader& reader, std::string* error_msg = nullptr,
      bool allow_qwen4_causal = false);

  /// Binds the target's tied token embedding and LM head from the target GGUF.
  /// DFlash drafters carry no embedding or head of their own; every Qwen
  /// drafter reuses a resident Qwen target model, but a target of another
  /// architecture (Raon-1-mini) is only available as a GGUF. The caller
  /// uploads both matrices afterwards. Sizes are validated against this
  /// drafter's own hidden size and vocabulary.
  [[nodiscard]] bool BindSharedTargetTensors(const core::GgufReader& target,
                                             std::string* error_msg = nullptr);

  /// Checks this drafter against an Inkling 2 target and binds its tap ids.
  /// Inkling's capture id N is the hidden state entering loop slot N (N =
  /// LoopSlotCount() is the final-norm row), the trainer's state N, so the
  /// stored ids apply unchanged. The draft scores the real (unpadded)
  /// vocabulary, the leading rows of the target's padded embedding and head;
  /// it must be a selector drafter that windows every layer, carries the
  /// target's embedding norm, reads target states as wide as the target's
  /// hidden size and caps its selector after the correction (or not at all).
  [[nodiscard]] bool BindInklingTarget(const core::ModelConfig& target,
                                       std::string* error_msg = nullptr);
};

}  // namespace superroc::speculative

#endif  // SUPERROC_MODELS_QWEN_DFLASH_WEIGHTS_HPP_
