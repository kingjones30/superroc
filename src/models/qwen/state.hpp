#ifndef SUPERROC_MODELS_QWEN_STATE_HPP_
#define SUPERROC_MODELS_QWEN_STATE_HPP_

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/model_config.hpp"
#include "src/core/quant/ggml_dequant.hpp"

namespace superroc::models {

/// Non-owning reference to a mapped tensor. Consumers validate the exact
/// formats supported for each tensor role.
struct QwenTensorRef {
  const void* data = nullptr;
  core::GgmlType type = core::GgmlType::kF32;
  std::size_t num_elements = 0;
  /// Bytes available from `data` to the end of its mapped storage region.
  /// Synthetic/in-process tensors default to unbounded trusted storage.
  std::size_t available_bytes = std::numeric_limits<std::size_t>::max();

  [[nodiscard]] bool empty() const noexcept {
    return data == nullptr || num_elements == 0;
  }

  [[nodiscard]] std::size_t EncodedSizeBytes() const noexcept {
    return superroc::quant::EncodedSizeBytes(type, num_elements);
  }

  [[nodiscard]] bool FitsAvailableStorage() const noexcept {
    const std::size_t encoded_bytes = EncodedSizeBytes();
    return encoded_bytes != 0 && encoded_bytes <= available_bytes;
  }

  [[nodiscard]] float Get(std::size_t index) const noexcept {
    if (type == core::GgmlType::kF32) {
      return static_cast<const float*>(data)[index];
    }
    if (type == core::GgmlType::kBF16) {
      const auto u16 = static_cast<const std::uint16_t*>(data)[index];
      const std::uint32_t u32 = static_cast<std::uint32_t>(u16) << 16;
      float f = 0.0F;
      std::memcpy(&f, &u32, sizeof(float));
      return f;
    }
    if (type == core::GgmlType::kF16) {
      return superroc::quant::Fp16ToFloat(
          static_cast<const std::uint16_t*>(data)[index]);
    }
    if (type == core::GgmlType::kQ8_K) {
      constexpr std::size_t kBlockSize = 256;
      const std::size_t block_idx = index / kBlockSize;
      const std::size_t pos = index % kBlockSize;
      const auto* block =
          reinterpret_cast<const superroc::quant::block_q8_K*>(data) +
          block_idx;
      return block->d * static_cast<float>(block->qs[pos]);
    }
    if (type == core::GgmlType::kQ8_0) {
      // Q8_0 block: fp16 scale + 32 int8 values (QK=32, 34 bytes).
      constexpr std::size_t kBlockSize = 32;
      const std::size_t block_idx = index / kBlockSize;
      const std::size_t pos = index % kBlockSize;
      const auto* block =
          reinterpret_cast<const superroc::quant::block_q8_0*>(data) +
          block_idx;
      return superroc::quant::Fp16ToFloat(block->d) *
             static_cast<float>(block->qs[pos]);
    }
    if (type == core::GgmlType::kQ3_K || type == core::GgmlType::kQ4_K ||
        type == core::GgmlType::kQ5_K || type == core::GgmlType::kQ6_K) {
      // QK=256 block-packed matmul weights. Dequantize the containing block via
      // the canonical (parity-tested) full-row dequant helpers, then index into
      // it. Previously this fell through to a silent 0.0F.
      constexpr std::size_t kBlockSize = 256;
      const std::size_t block_idx = index / kBlockSize;
      const std::size_t pos = index % kBlockSize;
      const std::size_t block_bytes =
          type == core::GgmlType::kQ3_K   ? sizeof(superroc::quant::block_q3_K)
          : type == core::GgmlType::kQ4_K ? sizeof(superroc::quant::block_q4_K)
          : type == core::GgmlType::kQ5_K ? sizeof(superroc::quant::block_q5_K)
                                          : sizeof(superroc::quant::block_q6_K);
      const auto* block_ptr =
          static_cast<const std::uint8_t*>(data) + block_idx * block_bytes;
      float block_buf[kBlockSize];
      switch (type) {
        case core::GgmlType::kQ3_K:
          superroc::quant::DequantizeQ3_K(block_ptr, block_buf, kBlockSize);
          break;
        case core::GgmlType::kQ4_K:
          superroc::quant::DequantizeQ4_K(block_ptr, block_buf, kBlockSize);
          break;
        case core::GgmlType::kQ5_K:
          superroc::quant::DequantizeQ5_K(block_ptr, block_buf, kBlockSize);
          break;
        case core::GgmlType::kQ6_K:
          superroc::quant::DequantizeQ6_K(block_ptr, block_buf, kBlockSize);
          break;
        default:
          break;
      }
      return block_buf[pos];
    }
    if (type == core::GgmlType::kIQ3_XXS) {
      constexpr std::size_t kBlockSize = 256;
      const std::size_t block_idx = index / kBlockSize;
      const std::size_t pos = index % kBlockSize;
      const std::size_t block_bytes = sizeof(superroc::quant::block_iq3_xxs);
      const auto* block_ptr =
          static_cast<const std::uint8_t*>(data) + block_idx * block_bytes;
      float block_buf[kBlockSize];
      superroc::quant::DequantizeIQ3_XXS(block_ptr, block_buf, kBlockSize);
      return block_buf[pos];
    }
    // Unsupported (or non-block-aligned) type: fail loudly instead of silently
    // returning 0.0F.
    assert(false && "QwenTensorRef::Get: unsupported GgmlType");
    std::abort();
  }

  [[nodiscard]] std::span<const float> AsFloatSpan() const noexcept {
    if (type == core::GgmlType::kF32 && data != nullptr) {
      return {static_cast<const float*>(data), num_elements};
    }
    return {};
  }
};

/// Tensor weight references for a single transformer layer block (Linear SSM or
/// Full Attention).
struct QwenLayerWeights {
  bool is_full_attention = false;

  // Common Layer Norms
  QwenTensorRef attn_norm;
  QwenTensorRef ffn_norm;

  // Full Attention Weights (every 4th block)
  QwenTensorRef attn_q;
  QwenTensorRef attn_k;
  QwenTensorRef attn_v;
  QwenTensorRef attn_output;
  QwenTensorRef attn_q_norm;
  QwenTensorRef attn_k_norm;
  // GLIMMER: sandwich post-norms. These are not aliases of ffn_norm.
  QwenTensorRef attn_post_norm;
  QwenTensorRef ffn_post_norm;

  // Linear Attention / SSM Weights (3 of 4 blocks)
  QwenTensorRef attn_qkv;
  QwenTensorRef attn_gate;
  QwenTensorRef ssm_a;
  QwenTensorRef ssm_conv1d;
  QwenTensorRef ssm_dt;
  QwenTensorRef ssm_alpha;
  QwenTensorRef ssm_beta;
  QwenTensorRef ssm_norm;
  QwenTensorRef ssm_out;

  // Feed Forward Network (dense SwiGLU). Empty on a KAT MoE layer.
  QwenTensorRef ffn_gate;
  QwenTensorRef ffn_up;
  QwenTensorRef ffn_down;

  // KAT: qwen35moe routed experts + gated shared expert. Empty on dense layers.
  bool is_moe = false;
  // true when the routed experts are K-quant/Q8_0 (non-FP4) and the
  // shared experts are Q8_0; serve takes the mmq + dense Q8_0 branch.
  bool moe_kquant = false;
  QwenTensorRef ffn_gate_inp;
  QwenTensorRef ffn_gate_exps;
  QwenTensorRef ffn_up_exps;
  QwenTensorRef ffn_down_exps;
  QwenTensorRef ffn_gate_inp_shexp;
  QwenTensorRef ffn_gate_shexp;
  QwenTensorRef ffn_up_shexp;
  QwenTensorRef ffn_down_shexp;
  // KAT: MTP block only (blk.num_layers). Trunk layers leave these empty.
  QwenTensorRef nextn_eh_proj;
  QwenTensorRef nextn_enorm;
  QwenTensorRef nextn_hnorm;
  QwenTensorRef nextn_shared_head_norm;
  // LFM2: short-conv operator and the sigmoid router's selection bias.
  bool is_shortconv = false;
  QwenTensorRef shortconv_conv;  // F32 [l_cache, hidden]: tap k of channel c at
                                 // index c * l_cache + k
  QwenTensorRef shortconv_in_proj;   // [hidden -> 3 * hidden]: rows B | C | X
  QwenTensorRef shortconv_out_proj;  // [hidden -> hidden]
  QwenTensorRef exp_probs_b;         // F32 [expert_count]
  QwenTensorRef attn_sinks;          // FLINT: F32 [num_attention_heads]
  // INKLING2 (inkling2_loop). Every field below is empty on other families.
  // Relative-bias attention: the projections of r (n_rel*n_head rows), the
  // per-bucket table (F32 [relative_dims][extent]) and the clips applied to
  // q and r before the dot products.
  QwenTensorRef attn_rel;       // [hidden, relative_dims * heads]
  QwenTensorRef attn_rel_bias;  // F32 [relative_dims, extent]
  QwenTensorRef attn_rel_clip;  // F32 [relative_dims, heads]
  QwenTensorRef attn_q_clip;    // F32 [head_dim, heads]
  /// The per-head sink logit is a projection of the q input, not a constant.
  QwenTensorRef attn_sink_proj;  // [hidden, heads]
  /// Depth-mix queries: the block-start mix of the attention input (one
  /// column on a local layer, three on a full one) and of the FFN input.
  QwenTensorRef attn_res_query;  // F32 [hidden, 1|3]
  QwenTensorRef ffn_res_query;   // F32 [hidden]
  // Short causal convolutions: the K and V operators, the input-dependent tap
  // projections of a full layer, and the output convolutions of the attention
  // and the FFN. F32 [conv_width, channels], tap k of channel c at
  // c * conv_width + k.
  QwenTensorRef attn_k_conv;
  QwenTensorRef attn_v_conv;
  QwenTensorRef attn_k_conv_proj;  // [hidden, conv_width * kv_heads] full only
  QwenTensorRef attn_v_conv_proj;  // [hidden, conv_width * kv_heads] full only
  QwenTensorRef attn_post_conv;    // [conv_width, hidden]
  QwenTensorRef ffn_post_conv;     // [conv_width, hidden]
  /// Full layers normalize the Q, K and V inputs separately.
  QwenTensorRef attn_q_inp_norm;
  QwenTensorRef attn_k_inp_norm;
  QwenTensorRef attn_v_inp_norm;
  /// The MoE's merged gate and up experts: [hidden, 2 * expert_ff, experts].
  QwenTensorRef ffn_gate_up_exps;
  /// A stock file's per-expert output scales (F32 [experts]); empty when the
  /// file carries none.
  QwenTensorRef ffn_gate_up_exps_scale;
  QwenTensorRef ffn_down_exps_scale;
  /// Re-entered core: the four cross-pass message queries and the down, gain
  /// and forget projections of each controller. Index order is q, k, v, ffn.
  QwenTensorRef loop_msg_query;                   // F32 [hidden, 4]
  std::array<QwenTensorRef, 4> loop_ctrl_down;    // [2 * hidden, gate_rank]
  std::array<QwenTensorRef, 4> loop_ctrl_gain;    // [gate_rank, hidden]
  std::array<QwenTensorRef, 4> loop_ctrl_forget;  // [gate_rank, hidden]
};

/// The first layer that carries experts, or null: LFM2 MoE, Flint and MiniCPM5
/// begin with dense layers.
template<typename Layers>
[[nodiscard]] auto FirstExpertLayer(const Layers& layers) noexcept
    -> decltype(&*layers.begin()) {
  for (const auto& layer : layers) {
    if (layer.is_moe)
      return &layer;
  }
  return nullptr;
}

/// Full model tensor references mapped directly from GGUF storage.
struct QwenModelWeights {
  core::ModelConfig config;
  QwenTensorRef token_embd;
  /// INKLING2: the RMS norm (with gamma) applied to the text embeddings.
  QwenTensorRef token_embd_norm;
  /// INKLING2: the depth-mix query of the output head's block mix.
  QwenTensorRef output_res_query;
  std::vector<QwenLayerWeights> layers;
  QwenTensorRef output_norm;
  QwenTensorRef output;
  // KAT: true when output.weight was absent and the head aliases token_embd.
  bool output_tied_to_token_embd = false;
  // KAT: MTP block at blk.mtp_block_index. Not an element of `layers`.
  // The trunk pass (ForwardModel) never executes it.
  std::optional<QwenLayerWeights> mtp;
  std::uint32_t mtp_block_index = 0;
  bool mtp_head_tied_to_output = false;
  bool mtp_embed_tied_to_token = false;

  /// Loads and binds weights from a GgufReader.
  [[nodiscard]] static std::optional<QwenModelWeights> LoadFromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr);
};

/// KAT: binds the MoE MTP (nextn) block tensors at blk.<block_index>,
/// validating its attention and expert shapes against `config`. The block is
/// bound beside the trunk: ForwardModel iterates layers.size()==num_layers,
/// so it never executes as a trunk layer.
[[nodiscard]] std::optional<QwenLayerWeights> LoadMoeMtpBlock(
    const core::GgufReader& reader, const core::ModelConfig& config,
    std::uint32_t block_index, std::string* error_msg);

/// Contiguous Key-Value Cache for auto-regressive generation.
class QwenKvCache {
public:
  QwenKvCache(std::uint32_t num_layers, std::uint32_t num_kv_heads,
              std::uint32_t max_context, std::uint32_t head_dim);

  void Reset() noexcept { current_pos_ = 0; }
  [[nodiscard]] std::uint32_t GetCurrentPos() const noexcept {
    return current_pos_;
  }
  void AdvancePos() noexcept { ++current_pos_; }

  [[nodiscard]] std::span<float> GetKeySlice(std::uint32_t layer,
                                             std::uint32_t kv_head,
                                             std::uint32_t pos) noexcept;
  [[nodiscard]] std::span<const float> GetKeySlice(
      std::uint32_t layer, std::uint32_t kv_head,
      std::uint32_t pos) const noexcept;

  [[nodiscard]] std::span<float> GetValueSlice(std::uint32_t layer,
                                               std::uint32_t kv_head,
                                               std::uint32_t pos) noexcept;
  [[nodiscard]] std::span<const float> GetValueSlice(
      std::uint32_t layer, std::uint32_t kv_head,
      std::uint32_t pos) const noexcept;

private:
  std::uint32_t num_layers_;
  std::uint32_t num_kv_heads_;
  std::uint32_t max_context_;
  std::uint32_t head_dim_;
  std::uint32_t current_pos_{0};
  std::vector<float> k_data_;
  std::vector<float> v_data_;
};

/// Preallocated activation scratch arena for zero-heap-allocation decode
/// passes.
struct QwenScratchArena {
  explicit QwenScratchArena(const core::ModelConfig& config);

  std::vector<float> buffer;
  std::span<float> hidden;
  std::span<float> normed;
  std::span<float> q;
  std::span<float> k;
  std::span<float> v;
  std::span<float> attn_scores;
  std::span<float> attn_out;
  std::span<float> mlp_gate;
  std::span<float> mlp_up;
  std::span<float> mlp_act;
  std::span<float> mlp_out;
  std::span<float> ssm_qkv;
  std::span<float> ssm_gate;
  std::span<float> ssm_out_buf;
  std::span<float> logits;
  // KAT: router logits and softmax probs. Empty unless config.is_moe.
  std::span<float> moe_logits;
  std::span<float> moe_probs;
};

}  // namespace superroc::models

#endif  // SUPERROC_MODELS_QWEN_STATE_HPP_
