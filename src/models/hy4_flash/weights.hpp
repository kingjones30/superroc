#ifndef SUPERROC_MODELS_HY4_FLASH_WEIGHTS_HPP_
#define SUPERROC_MODELS_HY4_FLASH_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/hy4_flash/config.hpp"

namespace superroc::models::hy4_flash {

// Non-owning view of one GGUF tensor. `cols` x `rows` follows the GGUF
// convention: cols (ne[0]) is the contiguous reduction dimension, rows
// (ne[1]) the output dimension, and `experts` (ne[2]) stacks whole matrices.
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
  // Encoded bytes of one row (`cols` elements) in this format.
  [[nodiscard]] std::size_t RowBytes() const noexcept;
};

// A 1-D F32 parameter: norms, biases, the router bias, sinks.
struct VectorRef {
  TensorRef tensor;
  [[nodiscard]] bool empty() const noexcept { return tensor.empty(); }
};

// The Engram table is never mapped: only its shard, file offset, length
// and type. The offset is relative to the mapped shard file, so a disk
// reader can pread the rows directly.
struct TableRef {
  std::uint64_t file_offset{0};
  std::uint64_t rows{0};
  std::uint32_t shard{0};
  core::GgmlType type{core::GgmlType::kF32};
  std::string_view name;
  [[nodiscard]] bool empty() const noexcept { return rows == 0; }
};

// The storage type of the Engram table's E4M3 rows (GGML number 43).
inline constexpr core::GgmlType kTableE4M3 = core::GgmlType::kE4M3;

// Weights of one trunk block. Sparse blocks fill the indexer fields, window
// blocks leave them empty; block 0 fills the dense FFN fields, the others
// the mixture fields; blocks 1, 11, 21 and 31 fill the Engram fields.
struct LayerWeights {
  bool sparse{false};
  std::uint32_t heads{0};

  VectorRef attn_norm;
  TensorRef attn_q_a;        ///< [3072 -> 1024].
  VectorRef attn_q_a_norm;   ///< [1024].
  TensorRef attn_kv_a_mqa;   ///< [3072 -> 576].
  VectorRef attn_kv_a_norm;  ///< [512].
  TensorRef attn_k_b;        ///< [192 -> 512] x heads.
  TensorRef attn_v_b;        ///< [512 -> 256] x heads.
  TensorRef attn_gate;       ///< [3072 -> heads * 256].
  TensorRef attn_q_b;        ///< [1024 -> heads * 256].
  TensorRef attn_output;     ///< [heads * 256 -> 3072].
  VectorRef attn_sinks;      ///< [heads].
  VectorRef post_attention_norm;
  VectorRef ffn_norm;
  VectorRef post_ffw_norm;
  TensorRef hc_attn_fn;  ///< [12288 x 8].
  VectorRef hc_attn_base;
  VectorRef hc_attn_scale;
  TensorRef hc_ffn_fn;  ///< [12288 x 8].
  VectorRef hc_ffn_base;
  VectorRef hc_ffn_scale;

  // Sparse blocks only.
  TensorRef indexer_attn_k;            ///< [3072 -> 128].
  TensorRef indexer_attn_q_b;          ///< [1024 -> 2048].
  VectorRef indexer_k_norm;            ///< [128].
  TensorRef indexer_proj;              ///< [3072 -> 16].
  TensorRef indexer_compressor_ape;    ///< [128 x 4].
  TensorRef indexer_compressor_gate;   ///< [128 x 128].
  TensorRef indexer_compressor_value;  ///< [128 x 128].
  VectorRef indexer_compressor_norm;   ///< [128].

  // Block 0 only: dense feed-forward.
  TensorRef ffn_gate;  ///< [3072 -> 13824].
  TensorRef ffn_up;    ///< [3072 -> 13824].
  TensorRef ffn_down;  ///< [13824 -> 3072].

  // Blocks 1..41: mixture plus one shared expert.
  TensorRef ffn_gate_inp;     ///< [3072 -> 512].
  VectorRef exp_probs_b;      ///< [512] bias.
  TensorRef ffn_gate_exps;    ///< [1536 -> 1536] x 512.
  TensorRef ffn_up_exps;      ///< [1536 -> 1536] x 512.
  TensorRef ffn_down_exps;    ///< [1536 -> 1536] x 512.
  TensorRef ffn_routed_down;  ///< [3072 -> 1536].
  TensorRef ffn_routed_up;    ///< [1536 -> 3072].
  TensorRef ffn_gate_shexp;   ///< [3072 -> 1536].
  TensorRef ffn_up_shexp;     ///< [3072 -> 1536].
  TensorRef ffn_down_shexp;   ///< [1536 -> 3072].

  // Blocks 1, 11, 21, 31 only.
  TensorRef engram_kv;           ///< [1536 -> 15360].
  TensorRef engram_kv_b;         ///< [3072 x 5].
  TensorRef engram_gate;         ///< [3072 x 4].
  TensorRef engram_hc_scale;     ///< [3072 x 4].
  TensorRef engram_lookup_norm;  ///< [96 x 16].
  VectorRef engram_pre_gamma;    ///< [3072].
};

// Device mirror of the weights: the same refs with device pointers. Small
// matrices stored as Q8_0 or BF16 arrive decoded to F32. Filled by the
// engine's upload; the table is not part of it.
struct DeviceWeights {
  TensorRef token_embd;
  TensorRef output;
  VectorRef output_norm;
  VectorRef output_hc_base;
  TensorRef output_hc_fn;
  VectorRef output_hc_scale;
  std::vector<LayerWeights> layers;
};

// The trunk artifact.
struct Weights {
  Hy4FlashConfig config;
  TensorRef token_embd;  ///< [3072 -> vocab].
  TensorRef output;      ///< [3072 -> vocab], untied.
  VectorRef output_norm;
  VectorRef output_hc_base;   ///< [4].
  TensorRef output_hc_fn;     ///< [12288 x 4].
  VectorRef output_hc_scale;  ///< [1].
  TableRef table;             ///< per_layer_token_embd, file offset only.
  std::vector<LayerWeights> layers;
  // Tensors bound by Bind(): every tensor of the file except the nextn
  // block's, which is counted as left out.
  std::uint64_t bound_tensors{0};
  std::uint64_t skipped_tensors{0};

  // Binds and validates the artifact against `config`. Every tensor is
  // checked for presence, exact shape and a supported storage type; the
  // payloads stay mapped. The Engram table keeps its file offset and is
  // never mapped. Tensors of block 42 (nextn) are counted as left out;
  // any other unknown tensor fails. Missing or wrong: false with the
  // tensor's name.
  [[nodiscard]] static std::optional<Weights> Bind(
      const core::GgufReader& reader, const Hy4FlashConfig& config,
      std::string* error_msg = nullptr);
};

// The message Bind fails with for `ref`'s row geometry (a quantized row
// whose width is not block aligned), or empty when it binds.
[[nodiscard]] std::string RowAlignmentErrorOf(const TensorRef& ref);

}  // namespace superroc::models::hy4_flash

#endif  // SUPERROC_MODELS_HY4_FLASH_WEIGHTS_HPP_
