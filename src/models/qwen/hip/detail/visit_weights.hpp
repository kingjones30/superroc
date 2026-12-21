#pragma once
#include <cstddef>
#include <cstdint>

namespace superroc::hip {
// One inventory for real uploads, preflight and FP4 warmup. The group
// after the last trunk layer holds shared weights and the MTP block.
template <class Weights, class Visitor>
bool VisitWeights(Weights& weights, Visitor visit) {
  const auto count = weights.layers.size();
  std::size_t group = count;
  const auto remap = [&](auto& tensor) {
    return visit(tensor, group);
  };
  bool remapped = remap(weights.token_embd) &&
                  remap(weights.output_norm) && remap(weights.output);
  // INKLING2: the embedding norm and the output head's block-mix query.
  remapped = remapped && remap(weights.token_embd_norm) &&
             remap(weights.output_res_query);
  const auto block = [&](auto& layer) {
    remapped = remapped && remap(layer.attn_norm) && remap(layer.attn_q) &&
               remap(layer.attn_k) && remap(layer.attn_v) &&
               remap(layer.attn_output) && remap(layer.attn_q_norm) &&
               remap(layer.attn_k_norm) && remap(layer.attn_qkv) &&
               remap(layer.attn_gate) && remap(layer.ssm_out) &&
               remap(layer.ssm_conv1d) && remap(layer.ssm_alpha) &&
               remap(layer.ssm_beta) && remap(layer.ssm_a) &&
               remap(layer.ssm_dt) && remap(layer.ssm_norm) &&
               remap(layer.ffn_norm) && remap(layer.ffn_gate) &&
               remap(layer.ffn_up) && remap(layer.ffn_down) &&
               remap(layer.attn_post_norm) &&  // GLIMMER
               remap(layer.ffn_post_norm) && remap(layer.ffn_gate_inp) &&
               remap(layer.ffn_gate_exps) && remap(layer.ffn_up_exps) &&
               remap(layer.ffn_down_exps) && remap(layer.ffn_gate_inp_shexp) &&
               remap(layer.ffn_gate_shexp) && remap(layer.ffn_up_shexp) &&
               remap(layer.ffn_down_shexp) && remap(layer.nextn_eh_proj) &&
               remap(layer.nextn_enorm) && remap(layer.nextn_hnorm) &&
               remap(layer.nextn_shared_head_norm) &&  // KAT:
               remap(layer.shortconv_conv) && remap(layer.shortconv_in_proj) &&
               remap(layer.shortconv_out_proj) && remap(layer.exp_probs_b) &&
               remap(layer.attn_sinks) &&
               // INKLING2: relative-bias attention, short convolutions, depth
               // mixes and the re-entered core's controllers.
               remap(layer.attn_rel) && remap(layer.attn_rel_bias) &&
               remap(layer.attn_rel_clip) && remap(layer.attn_q_clip) &&
               remap(layer.attn_sink_proj) && remap(layer.attn_res_query) &&
               remap(layer.ffn_res_query) && remap(layer.attn_k_conv) &&
               remap(layer.attn_v_conv) && remap(layer.attn_k_conv_proj) &&
               remap(layer.attn_v_conv_proj) && remap(layer.attn_post_conv) &&
               remap(layer.ffn_post_conv) && remap(layer.attn_q_inp_norm) &&
               remap(layer.attn_k_inp_norm) && remap(layer.attn_v_inp_norm) &&
               remap(layer.ffn_gate_up_exps) && remap(layer.loop_msg_query);
    for (std::uint32_t c = 0; c < 4; ++c) {
      remapped = remapped && remap(layer.loop_ctrl_down[c]) &&
                 remap(layer.loop_ctrl_gain[c]) &&
                 remap(layer.loop_ctrl_forget[c]);
    }
  };
  for (group = 0; group < count && remapped; ++group)
    block(weights.layers[group]);
  group = count;
  if (remapped && weights.mtp) block(*weights.mtp);
  return remapped;
}
}  // namespace superroc::hip
