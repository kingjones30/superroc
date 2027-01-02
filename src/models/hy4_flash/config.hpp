#ifndef SUPERROC_MODELS_HY4_FLASH_CONFIG_HPP_
#define SUPERROC_MODELS_HY4_FLASH_CONFIG_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"

namespace superroc::models::hy4_flash {

// One trunk block's attention kind, from
// hy_v4_flash.attention.sliding_window_pattern (false = sparse).
struct Hy4FlashLayer {
  bool sparse{false};      ///< Sparse (indexer) attention block.
  std::uint32_t heads{0};  ///< 32 sparse, 64 window.
  bool engram{false};      ///< In ple.layers: Engram before attention.
  bool dense_ffn{false};   ///< Block 0: dense feed-forward.
  bool moe{false};         ///< Blocks 1..41: routed experts + shared.
};

// Architecture parameters of a hy_v4_flash GGUF artifact.
//
// Every value is read from the file. ParseHy4FlashConfig fails closed: a
// missing or malformed key, a wrong general.architecture, or a value outside
// the geometry the kernels were written for leaves the config unset and
// fills error_msg with the GGUF key plus the file and expected numbers.
// Block block_count-1 is the nextn block (hy_v4_flash.nextn_predict_layers
// = 1): it is left on disk and never read. Trunk blocks are 0..41.
struct Hy4FlashConfig {
  std::uint32_t block_count{0};          ///< 43: trunk blocks plus nextn.
  std::uint32_t trunk_block_count{0};    ///< block_count - nextn (42).
  std::uint32_t context_length{0};       ///< 1048576.
  std::uint32_t hidden_size{0};          ///< embedding_length, 3072.
  std::uint32_t vocab_size{0};           ///< 120832.
  std::uint32_t feed_forward_length{0};  ///< Block 0 dense width, 13824.

  // Attention geometry.
  std::uint32_t q_lora_rank{0};       ///< 1024.
  std::uint32_t kv_lora_rank{0};      ///< 512.
  std::uint32_t key_length{0};        ///< kv_a width, 576.
  std::uint32_t value_length{0};      ///< kept rows, 512.
  std::uint32_t key_length_mla{0};    ///< 256.
  std::uint32_t value_length_mla{0};  ///< 256.
  std::uint32_t head_dim_rope{0};     ///< rope.dimension_count, 64.
  float rope_freq_base{0.0F};         ///< 1e7 (sparse blocks).
  float rope_freq_base_swa{0.0F};     ///< 1e4 (window blocks).
  float rms_eps{0.0F};                ///< layer_norm_rms_epsilon, 1e-5.
  std::uint32_t sliding_window{0};    ///< 512 rows including the token.

  // Mixture of experts.
  std::uint32_t expert_count{0};                ///< 512.
  std::uint32_t expert_used_count{0};           ///< 16.
  std::uint32_t expert_shared_count{0};         ///< 1.
  std::uint32_t expert_gating_func{0};          ///< 2 = sigmoid.
  bool expert_weights_norm{false};              ///< true.
  float expert_weights_scale{0.0F};             ///< 3.998.
  std::uint32_t expert_latent_length{0};        ///< Routed-down width, 1536.
  std::uint32_t expert_feed_forward_length{0};  ///< Expert width, 1536.
  std::uint32_t leading_dense_blocks{0};  ///< leading_dense_block_count, 1.

  // Indexer of the sparse blocks.
  std::uint32_t indexer_heads{0};       ///< 16.
  std::uint32_t indexer_key_length{0};  ///< 128.
  std::uint32_t indexer_top_k{0};       ///< 2048.
  std::uint32_t indexer_kpool{0};       ///< 4.

  // Residual streams.
  std::uint32_t stream_count{0};  ///< hyper_connection.count, 4.

  // Engram table geometry.
  std::uint32_t engram_row_dim{0};  ///< embedding_length_per_layer_input, 96.
  std::uint32_t engram_ngram{0};    ///< ple.ngram_size, 3.
  std::uint32_t engram_heads_per_ngram{0};        ///< ple.heads_per_ngram, 8.
  std::vector<std::uint32_t> engram_blocks;       ///< ple.layers, {1,11,21,31}.
  std::vector<std::uint64_t> engram_multipliers;  ///< ple.layer_multipliers.
  std::vector<std::uint64_t> engram_head_offsets;  ///< ple.head_offsets.
  std::vector<std::uint64_t> engram_head_sizes;    ///< ple.head_vocab_sizes.
  std::vector<std::uint32_t> token_map;  ///< engram.token_map, vocab entries.
  std::uint32_t engram_pad_id{0};        ///< engram.pad_token_id, 120002.

  // Tokenizer ids (tokenizer.ggml.*).
  std::uint32_t bos_token_id{0};  ///< 120000.
  std::uint32_t eos_token_id{0};  ///< 120025.
  std::uint32_t pad_token_id{0};  ///< 120002.
  bool add_bos_token{false};      ///< False: no bos is added to a prompt.
  bool add_eos_token{false};      ///< False.

  /// trunk_block_count entries, the derived kind of every trunk block.
  std::vector<Hy4FlashLayer> layers;

  /// Number of GGUF keys the parse read.
  std::uint32_t key_count{0};

  [[nodiscard]] bool IsSparse(std::uint32_t block) const noexcept {
    return block < layers.size() && layers[block].sparse;
  }
};

// Reads and validates the hy_v4_flash.* metadata and the tokenizer ids.
[[nodiscard]] std::optional<Hy4FlashConfig> ParseHy4FlashConfig(
    const core::GgufReader& reader, std::string* error_msg = nullptr);

}  // namespace superroc::models::hy4_flash

#endif  // SUPERROC_MODELS_HY4_FLASH_CONFIG_HPP_
