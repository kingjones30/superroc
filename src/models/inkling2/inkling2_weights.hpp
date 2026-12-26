#ifndef SUPERROC_MODELS_INKLING2_INKLING2_WEIGHTS_HPP_
#define SUPERROC_MODELS_INKLING2_INKLING2_WEIGHTS_HPP_

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/model_config.hpp"
#include "src/models/qwen/state.hpp"

namespace superroc::models {

/// One inkling2_loop transformer layer: relative-bias GQA attention with short
/// convs, sigmoid-routed MoE, and the depth-mix query vectors. Non-owning.
///
/// A layer is either local (sliding window, `is_swa`) or full. Local layers
/// carry one shared input norm (`attn_norm`); full layers carry separate Q, K
/// and V input norms plus input-dependent taps for the K and V convolutions.
/// Every layer but the first carries `attn_res_query`, the depth-mix query of
/// its block start (one column per local layer, three per full layer).
struct Inkling2LayerWeights {
  std::uint32_t index = 0;
  bool is_swa = false;
  bool has_block_mix = false;

  QwenTensorRef attn_norm;  // local layers only
  QwenTensorRef attn_q_inp_norm;
  QwenTensorRef attn_k_inp_norm;
  QwenTensorRef attn_v_inp_norm;
  QwenTensorRef attn_k_conv_proj;
  QwenTensorRef attn_v_conv_proj;

  QwenTensorRef attn_q;
  QwenTensorRef attn_k;
  QwenTensorRef attn_v;
  QwenTensorRef attn_output;
  /// sigmoid(attn_gate x) gates the attention output.
  QwenTensorRef attn_gate;
  QwenTensorRef attn_q_clip;
  QwenTensorRef attn_sink_proj;
  QwenTensorRef attn_rel;
  QwenTensorRef attn_rel_bias;
  QwenTensorRef attn_rel_clip;
  QwenTensorRef attn_k_conv;
  QwenTensorRef attn_v_conv;
  QwenTensorRef attn_post_conv;
  QwenTensorRef ffn_post_conv;
  QwenTensorRef attn_res_query;
  QwenTensorRef ffn_res_query;

  QwenTensorRef ffn_norm;
  QwenTensorRef ffn_gate_inp;
  QwenTensorRef exp_probs_b;
  QwenTensorRef ffn_gate_up_exps;
  QwenTensorRef ffn_down_exps;
  /// Optional per-expert output scales of a stock file (F32 [experts]);
  /// empty when the file carries none.
  QwenTensorRef ffn_gate_up_exps_scale;
  QwenTensorRef ffn_down_exps_scale;
};

/// The cross-pass control weights of one physical layer of the re-entered
/// core. Index order is q, k, v, ffn (llama.cpp's LOOP_CTRL_COUNT order).
struct Inkling2LoopLayerWeights {
  std::uint32_t index = 0;
  QwenTensorRef msg_query;
  std::array<QwenTensorRef, 4> ctrl_down;
  std::array<QwenTensorRef, 4> ctrl_gain;
  std::array<QwenTensorRef, 4> ctrl_forget;
};

/// Every tensor an inkling2_loop GGUF carries, bound by name with its exact
/// element type and shape. Anything else in the file is refused.
struct Inkling2ModelWeights {
  core::ModelConfig config;
  QwenTensorRef token_embd;
  QwenTensorRef token_embd_norm;
  QwenTensorRef output;
  QwenTensorRef output_norm;
  QwenTensorRef output_res_query;
  std::vector<Inkling2LayerWeights> layers;
  std::vector<Inkling2LoopLayerWeights> loop_layers;

  /// Binds `reader` for an inkling2_loop config, failing closed on a missing
  /// tensor, a wrong type or shape, or a tensor the family does not define.
  [[nodiscard]] static std::optional<Inkling2ModelWeights> LoadFromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr);
};

}  // namespace superroc::models

#endif  // SUPERROC_MODELS_INKLING2_INKLING2_WEIGHTS_HPP_
