#ifndef SUPERROC_MODELS_GEMMA4_CONFIG_HPP_
#define SUPERROC_MODELS_GEMMA4_CONFIG_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"

namespace superroc::models::gemma4 {

/// Architecture parameters of a `gemma4` GGUF artifact (Gemma 4 26B-A4B).
///
/// Every value is read from the file; nothing is defaulted from another
/// model. `FromGguf` fails closed: any missing or malformed key, a wrong
/// `general.architecture`, or a value outside the ranges the graph was
/// written for leaves the config unset and fills `error_msg`.
///
/// The layer map is `attention.sliding_window_pattern`, one entry per block:
/// true is a sliding-window layer, false a full-attention layer. It is read
/// verbatim and never inferred from a stride.
struct Config {
  std::uint32_t block_count{0};     ///< 30.
  std::uint32_t hidden_size{0};     ///< embedding_length, 2816.
  std::uint32_t context_length{0};  ///< 262144.
  std::uint32_t vocab_size{0};      ///< 262144, the tokenizer's token count.
  std::uint32_t feed_forward_length{0};  ///< 2112, the dense FFN.

  // Attention. Sliding layers and full layers have their own head width.
  std::uint32_t num_heads{0};         ///< attention.head_count, 16.
  std::uint32_t sliding_window{0};    ///< 1024, the sliding layers' window.
  std::uint32_t key_length{0};        ///< 512, the full layers' head dim.
  std::uint32_t value_length{0};      ///< 512.
  std::uint32_t key_length_swa{0};    ///< 256, the sliding layers' head dim.
  std::uint32_t value_length_swa{0};  ///< 256.
  std::uint32_t rope_dimension_count{0};      ///< 512: every dim rotates.
  std::uint32_t rope_dimension_count_swa{0};  ///< 256: every dim rotates.
  float rope_freq_base{0.0F};                 ///< 1e6, the full layers' theta.
  float rope_freq_base_swa{0.0F};  ///< 1e4, the sliding layers' theta.
  float rms_eps{0.0F};             ///< attention.layer_norm_rms_epsilon, 1e-6.

  // Mixture of experts (the routed branch of every layer). expert_count 0
  // is a dense model: the file carries no expert keys and no expert
  // tensors, the layer FFN is the dense GELU branch alone, and its output
  // goes through post_ffw_norm without the routed sum.
  std::uint32_t expert_count{0};                ///< 128; 0 = dense.
  std::uint32_t expert_used_count{0};           ///< 8; 0 when dense.
  std::uint32_t expert_feed_forward_length{0};  ///< 704, per expert.

  std::uint32_t shared_kv_layers{0};  ///< 0: no layer reads another layer's KV.
  std::uint32_t embedding_length_per_layer_input{0};  ///< 0.
  float final_logit_softcapping{0.0F};  ///< 30: tanh(x / 30) * 30.

  /// Per-block `attention.head_count_kv`: 8 on sliding layers, 2 on full.
  std::vector<std::uint32_t> head_count_kv;
  /// Per-block `attention.sliding_window_pattern` (1 = sliding window).
  std::vector<std::uint8_t> sliding_window_pattern;

  // Tokenizer ids (`tokenizer.ggml.*`).
  std::uint32_t bos_token_id{0};   ///< 2.
  std::uint32_t eos_token_id{0};   ///< 106.
  std::uint32_t unk_token_id{0};   ///< 3.
  std::uint32_t pad_token_id{0};   ///< 0.
  std::uint32_t mask_token_id{0};  ///< 4.
  bool add_bos_token{false};       ///< true.

  /// Number of GGUF keys FromGguf read (the config report).
  std::uint32_t key_count{0};

  /// Block `layer` is a sliding-window layer when its pattern entry is set.
  [[nodiscard]] bool IsSliding(std::uint32_t layer) const noexcept {
    return layer < sliding_window_pattern.size() &&
           sliding_window_pattern[layer] != 0;
  }
  /// A full-attention layer: K = V, 2 KV heads of the wide head dim.
  [[nodiscard]] bool IsFull(std::uint32_t layer) const noexcept {
    return layer < sliding_window_pattern.size() &&
           sliding_window_pattern[layer] == 0;
  }
  /// Width of one query, key or value head on block `layer`.
  [[nodiscard]] std::uint32_t HeadDim(std::uint32_t layer) const noexcept {
    return IsFull(layer) ? key_length : key_length_swa;
  }
  [[nodiscard]] std::uint32_t HeadCountKv(std::uint32_t layer) const noexcept {
    return layer < head_count_kv.size() ? head_count_kv[layer] : 0;
  }
  [[nodiscard]] std::uint32_t FullLayerCount() const noexcept {
    std::uint32_t n = 0;
    for (std::uint32_t i = 0; i < block_count; ++i) {
      n += IsFull(i) ? 1U : 0U;
    }
    return n;
  }

  /// Reads and validates the `gemma4.*` metadata and the tokenizer ids.
  /// Fails closed on any missing required key, on a wrong architecture, and
  /// on any value the graph was not written for.
  [[nodiscard]] static std::optional<Config> FromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr);
};

/// The input embedding scale: sqrt(hidden) in float (53.065998 for hidden
/// 2816), as the published converters, the other engines and the outside
/// reference records use. The checkpoint's own code rounds it to bfloat16
/// (53.0). Measured on the 102 file against noise arms (one ulp up, and the
/// mirror 53.132): in-turn perplexity at 53.0 +0.29 % (4K geomean) and
/// +0.63 % (32K), one ulp +0.25 %; drafted depth 3 pooled tok/s at 200 /
/// 1,100 tokens 82.3 / 93.1 (float), 85.4 / 96.5 (53.0), 71.2 / 90.1 (one
/// ulp), 75.3 / 90.6 (mirror). The gain at 53.0 is smaller than the noise
/// arms' swing, it comes from the target, not the drafter (the drafter's
/// acceptance is unchanged by its own scale), and the CPU reference at 53.0
/// parts from the outside record (top-1 1,050 -> 961 of 1,248 rows). The
/// float value is kept.
[[nodiscard]] float EmbeddingScale(std::uint32_t hidden) noexcept;

}  // namespace superroc::models::gemma4

#endif  // SUPERROC_MODELS_GEMMA4_CONFIG_HPP_
