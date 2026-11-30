#ifndef SUPERROC_MODELS_INKLING2_DSPARK_DSPARK_WEIGHTS_HPP_
#define SUPERROC_MODELS_INKLING2_DSPARK_DSPARK_WEIGHTS_HPP_

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/state.hpp"

namespace superroc::models {

/// Inkling 2 DSpark sidecar (llama.cpp variant DSPARK_INKLING2).
/// The file has no token table and no output matrix. Those stay on the target.
struct InkDsparkConfig {
  std::uint32_t n_layer = 0;
  std::uint32_t hidden = 0;
  std::uint32_t n_ff = 0;
  std::uint32_t n_head = 0;
  std::uint32_t n_kv = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t rotary_dim = 0;
  std::uint32_t vocab_padded = 0;
  std::uint32_t vocab_unpadded = 0;
  std::uint32_t block_size = 0;
  std::uint32_t markov_rank = 0;
  std::uint32_t mask_token_id = 0;
  /// Stored window plus one. The mask drops distances >= the stored window,
  /// so a stored 1024 attends the anchor and the 1024 positions before it.
  std::uint32_t runtime_window = 0;
  float rope_theta = 0;
  float rms_eps = 0;
  float softcap = 0;
  /// 1 when that draft layer is local. Layer 1 of this file is full.
  std::array<std::uint8_t, 3> local_layer{{0, 0, 0}};
  std::array<std::uint32_t, 4> taps{{0, 0, 0, 0}};
};

/// One draft layer: token-path GQA + SwiGLU, plus the context K/V used when
/// target taps are injected. Non-owning.
struct InkDsparkLayer {
  QwenTensorRef attn_norm;
  QwenTensorRef attn_q;
  QwenTensorRef attn_k;
  QwenTensorRef attn_v;
  QwenTensorRef attn_output;
  QwenTensorRef attn_q_norm;
  QwenTensorRef attn_k_norm;
  QwenTensorRef ffn_norm;
  QwenTensorRef ffn_gate;
  QwenTensorRef ffn_up;
  QwenTensorRef ffn_down;
  QwenTensorRef attn_k_ctx;
  QwenTensorRef attn_v_ctx;
  QwenTensorRef attn_k_ctx_norm;
  QwenTensorRef dflare_norm;
};

struct InkDsparkWeights {
  InkDsparkConfig config;
  QwenTensorRef fuse;             // F32 [4, 4], one row per layer plus anchor
  QwenTensorRef dspark_norm;      // F32 [hidden]
  QwenTensorRef hidden_out;       // BF16 [rank, hidden]
  QwenTensorRef hidden_out_bias;  // F32 [hidden]
  QwenTensorRef joint_proj;       // BF16 [2*hidden+2*rank, 3*rank]
  QwenTensorRef joint_proj_bias;  // F32 [3*rank]
  QwenTensorRef markov_w1;        // BF16 [rank, vocab_padded]
  QwenTensorRef mask_embd;        // F32 [hidden]
  QwenTensorRef output_norm;      // F32 [hidden]
  std::array<InkDsparkLayer, 3> layers{};

  /// Binds the Unsloth Inkling DSpark sidecar. Refuses a stock DSpark file
  /// (those need markov_w2 and fc, which this variant does not have).
  [[nodiscard]] static std::optional<InkDsparkWeights> LoadFromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr);
};

/// Target tensors the drafter borrows. The sidecar does not carry them.
struct InkDsparkTargetHead {
  QwenTensorRef token_embd;       // Q8_0 [hidden, vocab_padded]
  QwenTensorRef token_embd_norm;  // F32 [hidden]
  QwenTensorRef output;           // Q8_0 [hidden, vocab_padded]
  float rms_eps = 0;

  [[nodiscard]] static std::optional<InkDsparkTargetHead> Bind(
      const core::GgufReader& reader, const InkDsparkConfig& draft,
      std::string* error_msg = nullptr);
};

}  // namespace superroc::models

#endif  // SUPERROC_MODELS_INKLING2_DSPARK_DSPARK_WEIGHTS_HPP_
