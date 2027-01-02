#ifndef SUPERROC_MODELS_QWEN38_FLASH_NEXT_WEIGHTS_HPP_
#define SUPERROC_MODELS_QWEN38_FLASH_NEXT_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen38_flash_next/config.hpp"

namespace superroc::models::qwen38_flash_next {

/// Optional host destinations for independent predictor qualification.
/// Every populated span contains the final complete row of its stage.
struct MtpTrace {
  std::span<float> normalized_hidden;
  std::span<float> fused;
  std::span<float> attention;
  std::span<float> hidden;
  std::span<float> head;
  std::span<float> ffn_input;
  std::span<float> ffn_output;
  [[nodiscard]] bool Valid(std::size_t H, std::size_t D) const noexcept {
    for (const auto row : {normalized_hidden, fused, attention, hidden})
      if (!row.empty() && row.size() != D)
        return false;
    for (const auto row : {head, ffn_input, ffn_output})
      if (!row.empty() && row.size() != H)
        return false;
    return true;
  }
};

/// Non-owning view of one GGUF tensor. `rows` x `cols` follows the GGUF
/// convention: cols (ne[0]) is the contiguous reduction dimension, rows
/// (ne[1]) the output dimension, and `experts` (ne[2]) stacks whole matrices.
struct TensorRef {
  const void* data{nullptr};
  core::GgmlType type{core::GgmlType::kF32};
  std::uint64_t cols{0};
  std::uint64_t rows{1};
  std::uint64_t experts{1};
  std::uint64_t file_offset{0};  ///< Byte offset inside the owning shard.
  std::uint32_t shard{0};        ///< Mapped region index in the reader.
  std::string_view name;
  bool packed16{false};

  [[nodiscard]] bool empty() const noexcept { return data == nullptr; }
  [[nodiscard]] std::uint64_t ElementCount() const noexcept {
    return cols * rows * experts;
  }
  /// Encoded bytes of one row (`cols` elements) in this format.
  [[nodiscard]] std::size_t RowBytes() const noexcept;
  [[nodiscard]] std::size_t SizeBytes() const noexcept {
    return RowBytes() * rows * experts;
  }
  /// Base address of one stacked expert matrix.
  [[nodiscard]] const std::uint8_t* Expert(std::uint64_t e) const noexcept {
    return static_cast<const std::uint8_t*>(data) + RowBytes() * rows * e;
  }
};

/// Two hyper-connection mixers per layer plus the output head mixer share
/// this shape; `inject` is absent on the head mixer.
struct HcMixer {
  TensorRef norm;    ///< [hc_dim] grouped RMSNorm gamma, (1 + w) folded.
  TensorRef down;    ///< [hc_dim -> low_rank]
  TensorRef up;      ///< [low_rank -> hc_dim]
  TensorRef inject;  ///< [hc_dim -> hc_count], empty on the head mixer.
};

struct LayerWeights {
  bool linear{false};
  HcMixer hc_attn;
  HcMixer hc_ffn;

  // Gated DeltaNet (linear layers).
  TensorRef ssm_qkv;     ///< [hidden -> 2*key_dim + value_dim]
  TensorRef ssm_gate;    ///< [hidden -> value_dim], the z output gate.
  TensorRef ssm_conv1d;  ///< [conv_kernel, channels]
  TensorRef ssm_alpha;   ///< [hidden -> v_heads]
  TensorRef ssm_beta;    ///< [hidden -> v_heads]
  TensorRef ssm_dt;      ///< [v_heads] softplus bias
  TensorRef ssm_a;       ///< [v_heads] = -exp(A_log)
  TensorRef ssm_norm;    ///< [ssm_head_dim]
  TensorRef ssm_out;     ///< [value_dim -> hidden]

  // Gated GQA + QSA indexer (attention layers).
  TensorRef attn_q;       ///< [hidden -> heads * 2 * head_dim], q|gate per head
  TensorRef attn_k;       ///< [hidden -> kv_heads * head_dim]
  TensorRef attn_v;       ///< [hidden -> kv_heads * head_dim]
  TensorRef attn_out;     ///< [heads * head_dim -> hidden]
  TensorRef attn_q_norm;  ///< [head_dim]
  TensorRef attn_k_norm;  ///< [head_dim]
  TensorRef indexer_q;    ///< [hidden -> indexer_heads * indexer_dim]
  TensorRef indexer_k;    ///< [hidden -> indexer_dim]
  TensorRef indexer_q_norm;
  TensorRef indexer_k_norm;

  // PLE n-gram injection (one linear layer).
  TensorRef ple_key;         ///< [ple_dim -> hc_dim]
  TensorRef ple_value;       ///< [ple_dim -> hidden]
  TensorRef ple_norm_key;    ///< [hc_dim]
  TensorRef ple_norm_query;  ///< [hc_dim]
  TensorRef ple_norm_conv;   ///< [hc_dim]
  TensorRef ple_conv1d;      ///< [conv_kernel, hc_dim]

  // Mixture of experts.
  TensorRef router;         ///< [hidden -> num_experts] F32
  TensorRef ffn_gate_exps;  ///< [hidden -> expert_ff] x experts
  TensorRef ffn_up_exps;    ///< [hidden -> expert_ff] x experts
  TensorRef ffn_down_exps;  ///< [expert_ff -> hidden] x experts
  // Two levels of experts: when ffn_exps_place is bound, ffn_*_exps is the
  // high stack ([cols, rows, H], ROCmFP5) and the *_low tensors the low
  // stack ([cols, rows, L], ROCmFP4_FAST). Empty without a place tensor.
  TensorRef ffn_gate_low;    ///< [hidden -> expert_ff] x L
  TensorRef ffn_up_low;      ///< [hidden -> expert_ff] x L
  TensorRef ffn_down_low;    ///< [expert_ff -> hidden] x L
  TensorRef ffn_exps_place;  ///< [experts] I32: >= 0 is the high-stack index,
                             ///< < 0 is -1 minus the low-stack index
  TensorRef shexp_gate_inp;  ///< [hidden] -> scalar sigmoid gate
  TensorRef shexp_gate;      ///< [hidden -> shared_ff]
  TensorRef shexp_up;        ///< [hidden -> shared_ff]
  TensorRef shexp_down;      ///< [shared_ff -> hidden]

  // Speculative `nextn` block only.
  TensorRef nextn_enorm;  ///< [hidden]
  TensorRef nextn_hnorm;  ///< [hc_dim], one RMS denominator across all streams
  TensorRef nextn_eh_proj;  ///< GGUF rows: [fc_embedding | fc_hidden]
  HcMixer nextn_head;       ///< Output mixer of the draft block.
};

/// One block's two-level expert stacks: the high stack (ROCmFP5) under the
/// old names, the low stack (ROCmFP4_FAST) under _low, and the I32 place map
/// in the file's high-first order (place[e] is e below H, -1-(e-H) above).
struct TwoLevelStacks {
  TensorRef gate;      ///< [hidden -> expert_ff] x H, ROCmFP5
  TensorRef up;        ///< [hidden -> expert_ff] x H, ROCmFP5
  TensorRef down;      ///< [expert_ff -> hidden] x H, ROCmFP5
  TensorRef gate_low;  ///< [hidden -> expert_ff] x L, ROCmFP4_FAST
  TensorRef up_low;    ///< [hidden -> expert_ff] x L, ROCmFP4_FAST
  TensorRef down_low;  ///< [expert_ff -> hidden] x L, ROCmFP4_FAST
  TensorRef place;     ///< [experts] I32 high-first map
};

/// Binds and checks one block's two-level expert set from the reader alone:
/// only the reader, the block number, the hidden size, the expert width and
/// the expert count. Fails with a message naming blk.N when a tensor is
/// missing, misshaped, mistyped, or the place table is not high-first.
[[nodiscard]] std::optional<TwoLevelStacks> BindTwoLevelBlock(
    const core::GgufReader& reader, std::uint32_t block,
    std::uint64_t hidden_size, std::uint64_t expert_ff,
    std::uint64_t num_experts, std::string* error_msg = nullptr);

/// First pass over the trunk bind: runs the same binder code in plan mode and
/// returns the tensors a real bind would refuse for their type, each with the
/// type the engine takes instead. Empty for files that bind as they are (and
/// for files whose config does not parse: the real bind reports that error).
[[nodiscard]] std::vector<core::GgufReader::TensorConversion> PlanConversions(
    const core::GgufReader& reader);

/// The same for the MTP draft file, planned against the trunk config.
[[nodiscard]] std::vector<core::GgufReader::TensorConversion>
PlanMtpConversions(const core::GgufReader& reader, const Config& trunk);

struct ModelWeights {
  Config config;
  TensorRef token_embd;  ///< [hidden -> vocab]
  TensorRef output;      ///< [hidden -> vocab]
  HcMixer hc_head;       ///< Final mixer, doubles as the output norm.
  TensorRef ple_table;   ///< [ple_head_dim, ple_rows], read from disk only.
  std::vector<LayerWeights> layers;

  /// Binds and validates the trunk artifact. Tensor payloads stay mapped and
  /// untouched; only headers are read.
  [[nodiscard]] static std::optional<ModelWeights> Bind(
      const core::GgufReader& reader, std::string* error_msg = nullptr);
};

/// The MTP draft block. The stock `shared-*` sidecar borrows the trunk's
/// token embedding and LM head and names its draft mixer
/// `blk.N.nextn.hc_head_*`. The ROC sidecar
/// (`mtp-Qwen3.8-Flash-Next-Q8_0`) instead carries `token_embd`, `output`,
/// and top-level `output_hc_*` — the tensors the fork's `graph_mtp` reads
/// as `model.tok_embd` / `model.output` / `model.hc_head`. Those three stay
/// empty on the stock sidecar.
struct MtpWeights {
  Config config;
  LayerWeights block;
  TensorRef token_embd;
  TensorRef output;
  /// SUPERROC_FN_COMPACT_HEAD=1 only (compact_head.hpp): r x hidden
  /// projection and draft-prefix-rows x r compact head. Empty otherwise.
  TensorRef compact_proj;
  TensorRef compact_head;

  [[nodiscard]] static std::optional<MtpWeights> Bind(
      const core::GgufReader& reader, const Config& trunk,
      std::string* error_msg = nullptr);
};

}  // namespace superroc::models::qwen38_flash_next

#endif  // SUPERROC_MODELS_QWEN38_FLASH_NEXT_WEIGHTS_HPP_
