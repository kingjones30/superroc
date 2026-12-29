#include "src/models/inkling2/inkling2_weights.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace superroc::models {
namespace {

QwenTensorRef ExtractTensorRef(const core::GgufReader& reader,
                               std::string_view name) {
  const auto* tensor = reader.FindTensor(name);
  if (tensor == nullptr || tensor->data == nullptr) {
    return {};
  }
  const auto tensor_address = reinterpret_cast<std::uintptr_t>(tensor->data);
  std::size_t available_bytes = 0;
  for (const auto& region : reader.GetMappedRegions()) {
    const auto region_address = reinterpret_cast<std::uintptr_t>(region.data);
    if (tensor_address >= region_address) {
      const auto offset = tensor_address - region_address;
      if (offset < region.size) {
        available_bytes = region.size - offset;
        break;
      }
    }
  }
  return {.data = tensor->data,
          .type = tensor->type,
          .num_elements = tensor->ElementCount(),
          .available_bytes = available_bytes};
}

/// The binder's checks: name present, rank, per-axis dims, element type, and
/// that the mapped storage really holds the encoded tensor.
class Binder {
public:
  Binder(const core::GgufReader& reader,
         std::unordered_set<std::string_view>* bound, std::string* error_msg)
      : reader_(reader), bound_(bound), error_msg_(error_msg) {}

  bool Ok(const QwenTensorRef& ref, core::GgmlType type,
          std::initializer_list<std::uint64_t> dims, std::string_view name) {
    const auto* info = reader_.FindTensor(name);
    if (info == nullptr) {
      return Fail("missing tensor " + std::string(name));
    }
    // ggml omits trailing axes of extent 1, so a request of {2304, 1} is
    // satisfied by the file's rank-1 {2304}: blk.N.attn_res_query.weight
    // ships that way on the SWA layers and {2304, 3} on the full ones.
    if (info->dimensions.size() > dims.size()) {
      return Fail("tensor rank mismatch for " + std::string(name) + ": " +
                  std::to_string(info->dimensions.size()) + " axes, expected " +
                  std::to_string(dims.size()));
    }
    std::size_t axis = 0;
    for (const std::uint64_t expected : dims) {
      const std::uint64_t found =
          axis < info->dimensions.size() ? info->dimensions[axis] : 1U;
      if (found != expected) {
        return Fail("tensor dimension mismatch for " + std::string(name) +
                    ": axis " + std::to_string(axis) + " expected " +
                    std::to_string(expected) + " found " +
                    std::to_string(found));
      }
      ++axis;
    }
    if (ref.type != type) {
      return Fail("tensor type mismatch for " + std::string(name) + ": is " +
                  std::string(core::ToString(ref.type)) + " expected " +
                  std::string(core::ToString(type)));
    }
    if (!ref.empty() && !ref.FitsAvailableStorage()) {
      return Fail("tensor storage too small for " + std::string(name));
    }
    bound_->insert(info->name);
    return true;
  }

  /// Expert tensors: the file's own quantization per layer, so the accepted
  /// set is the formats this family ships in. The packed paths run Q8_0 and
  /// the three ROCmFP4 expert types (100/101/136) plus ROCmFP5 (141); a stock
  /// file's NVFP4 and Q5_K experts run through the stock helper.
  bool OkExpert(const QwenTensorRef& ref,
                std::initializer_list<std::uint64_t> dims,
                std::string_view name) {
    if (ref.type != core::GgmlType::kIQ4_NL &&
        ref.type != core::GgmlType::kQ8_0 &&
        ref.type != core::GgmlType::kQ4_0_ROCMFP4 &&
        ref.type != core::GgmlType::kQ4_0_ROCMFP4_FAST &&
        ref.type != core::GgmlType::kQ4_0_ROCMFP4_FINE &&
        ref.type != core::GgmlType::kQ5_0_ROCMFP5 &&
        ref.type != core::GgmlType::kNVFP4 &&
        ref.type != core::GgmlType::kQ5_K) {
      return Fail("expert tensor " + std::string(name) + " is " +
                  std::string(core::ToString(ref.type)) +
                  "; inkling2 experts run as IQ4_NL, Q8_0, ROCmFP4, ROCmFP5, "
                  "NVFP4 or Q5_K");
    }
    return Ok(ref, ref.type, dims, name);
  }

  /// The gate and up stack's type picks a layer's path. The packed paths read
  /// both stacks by that type; the stock path reads each by its own, Q8_0 down
  /// experts too, but has no ROCmFP4.
  bool OkExpertPair(const QwenTensorRef& gate_up, const QwenTensorRef& down,
                    const std::string& prefix) {
    const auto fp4 = [](core::GgmlType t) {
      return t == core::GgmlType::kQ4_0_ROCMFP4 ||
             t == core::GgmlType::kQ4_0_ROCMFP4_FAST ||
             t == core::GgmlType::kQ4_0_ROCMFP4_FINE ||
             t == core::GgmlType::kQ5_0_ROCMFP5;
    };
    if (gate_up.type != down.type && (gate_up.type == core::GgmlType::kQ8_0 ||
                                      fp4(gate_up.type) || fp4(down.type))) {
      return Fail(prefix + "ffn_gate_up_exps.weight is " +
                  std::string(core::ToString(gate_up.type)) +
                  " and ffn_down_exps.weight is " +
                  std::string(core::ToString(down.type)) +
                  ": Q8_0 and ROCmFP4 experts share one type in a layer");
    }
    return true;
  }

  /// Sink and short-conv tap projections: Q8_0 in quantized files, BF16 in
  /// the stock file (type 30, 2 bytes per value; EncodedSizeBytes already
  /// sizes BF16 that way, so the storage check below needs no branch).
  /// LaunchGEMV dispatches both; anything else fails closed naming the
  /// tensor, its type and what would work.
  bool OkSinkConv(const QwenTensorRef& ref,
                  std::initializer_list<std::uint64_t> dims,
                  std::string_view name) {
    if (ref.type != core::GgmlType::kQ8_0 &&
        ref.type != core::GgmlType::kBF16) {
      return Fail("dense tensor " + std::string(name) + " is " +
                  std::string(core::ToString(ref.type)) +
                  "; attn sink/conv projections run as Q8_0 or BF16");
    }
    return Ok(ref, ref.type, dims, name);
  }

  /// Dense matmul tensors: Q8_0 in every file, ROCmFP4 in the file
  /// (q/k/v/rel + output head type 100, attn_output/gate type 101).
  /// LaunchGEMV already dispatches both; anything else fails closed.
  bool OkMat(const QwenTensorRef& ref,
             std::initializer_list<std::uint64_t> dims, std::string_view name) {
    if (ref.type != core::GgmlType::kQ8_0 &&
        ref.type != core::GgmlType::kQ4_0_ROCMFP4 &&
        ref.type != core::GgmlType::kQ4_0_ROCMFP4_FAST) {
      return Fail("dense tensor " + std::string(name) + " is " +
                  std::string(core::ToString(ref.type)) +
                  "; inkling2 dense matrices are Q8_0 or ROCmFP4");
    }
    return Ok(ref, ref.type, dims, name);
  }

  /// False once any check failed: the checks short-circuit at the call site,
  /// so the caller verifies this before using the bound weights.
  [[nodiscard]] bool ok() const noexcept { return ok_; }

private:
  bool Fail(const std::string& message) {
    if (error_msg_ != nullptr) {
      *error_msg_ = message;
    }
    ok_ = false;
    return false;
  }

  const core::GgufReader& reader_;
  std::unordered_set<std::string_view>* bound_;
  std::string* error_msg_;
  bool ok_{true};
};

}  // namespace

std::optional<Inkling2ModelWeights> Inkling2ModelWeights::LoadFromGguf(
    const core::GgufReader& reader, std::string* error_msg) {
  const auto config_opt = reader.ExtractModelConfig(error_msg);
  if (!config_opt.has_value()) {
    return std::nullopt;
  }
  const core::ModelConfig& config = *config_opt;
  if (!config.inkling2) {
    if (error_msg != nullptr) {
      *error_msg = "inkling2 weights binder needs an inkling2_loop file, got " +
                   config.architecture;
    }
    return std::nullopt;
  }
  auto fail = [&](const std::string& message) {
    if (error_msg != nullptr) {
      *error_msg = message;
    }
    return std::optional<Inkling2ModelWeights>{std::nullopt};
  };

  const std::uint64_t n_embd = config.hidden_size;
  const std::uint64_t n_head = config.num_attention_heads;
  const std::uint64_t n_head_kv = config.num_key_value_heads;
  const std::uint64_t head_dim = config.head_dim;
  const std::uint64_t n_rel = config.relative_dims;
  const std::uint64_t n_conv = config.conv_width;
  const std::uint64_t n_expert = config.expert_count;
  const std::uint64_t n_ff_exp = config.expert_feed_forward_length;
  const std::uint64_t rank = config.loop_gate_rank;

  std::unordered_set<std::string_view> bound;
  Binder binder(reader, &bound, error_msg);

  Inkling2ModelWeights weights;
  weights.config = config;
  weights.token_embd = ExtractTensorRef(reader, "token_embd.weight");
  weights.token_embd_norm = ExtractTensorRef(reader, "token_embd_norm.weight");
  weights.output = ExtractTensorRef(reader, "output.weight");
  weights.output_norm = ExtractTensorRef(reader, "output_norm.weight");
  weights.output_res_query =
      ExtractTensorRef(reader, "output_res_query.weight");
  if (!binder.Ok(weights.token_embd, core::GgmlType::kQ8_0,
                 {n_embd, config.vocab_size}, "token_embd.weight") ||
      !binder.Ok(weights.token_embd_norm, core::GgmlType::kF32, {n_embd},
                 "token_embd_norm.weight") ||
      !binder.OkMat(weights.output, {n_embd, config.vocab_size},
                    "output.weight") ||
      !binder.Ok(weights.output_norm, core::GgmlType::kF32, {n_embd},
                 "output_norm.weight") ||
      !binder.Ok(weights.output_res_query, core::GgmlType::kF32, {n_embd},
                 "output_res_query.weight")) {
    return std::nullopt;
  }
  if (!binder.ok()) {
    return std::nullopt;
  }

  // token_embd_norm is Inkling's text-embedding norm: the embedding is
  // normalized before the stack, the output norm after it.
  weights.layers.resize(config.num_layers);
  for (std::uint32_t i = 0; i < config.num_layers; ++i) {
    Inkling2LayerWeights& layer = weights.layers[i];
    layer.index = i;
    layer.is_swa = config.LayerIsInklingSwa(i);
    layer.has_block_mix = i > 0;
    const std::string p = "blk." + std::to_string(i) + ".";
    // The relative-bias table extent: the window for a local layer, the
    // relative extent for a full one (identical in the target files, but the
    // keys are separate and each layer uses its own).
    const std::uint64_t n_extent =
        layer.is_swa ? config.swa_window : config.relative_extent;
    const std::uint64_t attn = head_dim * n_head;
    const std::uint64_t kv = head_dim * n_head_kv;

    layer.attn_q = ExtractTensorRef(reader, p + "attn_q.weight");
    layer.attn_k = ExtractTensorRef(reader, p + "attn_k.weight");
    layer.attn_v = ExtractTensorRef(reader, p + "attn_v.weight");
    layer.attn_output = ExtractTensorRef(reader, p + "attn_output.weight");
    layer.attn_gate = ExtractTensorRef(reader, p + "attn_gate.weight");
    layer.attn_q_clip = ExtractTensorRef(reader, p + "attn_q_clip.weight");
    layer.attn_sink_proj =
        ExtractTensorRef(reader, p + "attn_sink_proj.weight");
    layer.attn_rel = ExtractTensorRef(reader, p + "attn_rel.weight");
    layer.attn_rel_bias = ExtractTensorRef(reader, p + "attn_rel_bias.weight");
    layer.attn_rel_clip = ExtractTensorRef(reader, p + "attn_rel_clip.weight");
    layer.attn_k_conv = ExtractTensorRef(reader, p + "attn_k_conv.weight");
    layer.attn_v_conv = ExtractTensorRef(reader, p + "attn_v_conv.weight");
    layer.attn_post_conv =
        ExtractTensorRef(reader, p + "attn_post_conv.weight");
    layer.ffn_post_conv = ExtractTensorRef(reader, p + "ffn_post_conv.weight");
    layer.attn_norm = ExtractTensorRef(reader, p + "attn_norm.weight");
    layer.attn_q_inp_norm =
        ExtractTensorRef(reader, p + "attn_q_inp_norm.weight");
    layer.attn_k_inp_norm =
        ExtractTensorRef(reader, p + "attn_k_inp_norm.weight");
    layer.attn_v_inp_norm =
        ExtractTensorRef(reader, p + "attn_v_inp_norm.weight");
    layer.attn_k_conv_proj =
        ExtractTensorRef(reader, p + "attn_k_conv_proj.weight");
    layer.attn_v_conv_proj =
        ExtractTensorRef(reader, p + "attn_v_conv_proj.weight");
    layer.attn_res_query =
        ExtractTensorRef(reader, p + "attn_res_query.weight");
    layer.ffn_res_query = ExtractTensorRef(reader, p + "ffn_res_query.weight");
    layer.ffn_norm = ExtractTensorRef(reader, p + "ffn_norm.weight");
    layer.ffn_gate_inp = ExtractTensorRef(reader, p + "ffn_gate_inp.weight");
    layer.exp_probs_b = ExtractTensorRef(reader, p + "exp_probs_b.bias");
    layer.ffn_gate_up_exps =
        ExtractTensorRef(reader, p + "ffn_gate_up_exps.weight");
    layer.ffn_down_exps = ExtractTensorRef(reader, p + "ffn_down_exps.weight");
    layer.ffn_gate_up_exps_scale =
        ExtractTensorRef(reader, p + "ffn_gate_up_exps.scale");
    layer.ffn_down_exps_scale =
        ExtractTensorRef(reader, p + "ffn_down_exps.scale");

    if (!binder.OkMat(layer.attn_q, {n_embd, attn}, p + "attn_q.weight") ||
        !binder.OkMat(layer.attn_k, {n_embd, kv}, p + "attn_k.weight") ||
        !binder.OkMat(layer.attn_v, {n_embd, kv}, p + "attn_v.weight") ||
        !binder.OkMat(layer.attn_output, {attn, n_embd},
                      p + "attn_output.weight") ||
        !binder.OkMat(layer.attn_gate, {n_embd, attn},
                      p + "attn_gate.weight") ||
        !binder.Ok(layer.attn_q_clip, core::GgmlType::kF32, {head_dim, n_head},
                   p + "attn_q_clip.weight") ||
        !binder.OkSinkConv(layer.attn_sink_proj, {n_embd, n_head},
                           p + "attn_sink_proj.weight") ||
        !binder.OkMat(layer.attn_rel, {n_embd, n_rel * n_head},
                      p + "attn_rel.weight") ||
        !binder.Ok(layer.attn_rel_bias, core::GgmlType::kF32, {n_rel, n_extent},
                   p + "attn_rel_bias.weight") ||
        !binder.Ok(layer.attn_rel_clip, core::GgmlType::kF32, {n_rel, n_head},
                   p + "attn_rel_clip.weight") ||
        !binder.Ok(layer.attn_k_conv, core::GgmlType::kF32, {n_conv, kv},
                   p + "attn_k_conv.weight") ||
        !binder.Ok(layer.attn_v_conv, core::GgmlType::kF32, {n_conv, kv},
                   p + "attn_v_conv.weight") ||
        !binder.Ok(layer.attn_post_conv, core::GgmlType::kF32, {n_conv, n_embd},
                   p + "attn_post_conv.weight") ||
        !binder.Ok(layer.ffn_post_conv, core::GgmlType::kF32, {n_conv, n_embd},
                   p + "ffn_post_conv.weight")) {
      return std::nullopt;
    }
    if (layer.is_swa) {
      if (!binder.Ok(layer.attn_norm, core::GgmlType::kF32, {n_embd},
                     p + "attn_norm.weight")) {
        return std::nullopt;
      }
    } else if (!binder.Ok(layer.attn_q_inp_norm, core::GgmlType::kF32, {n_embd},
                          p + "attn_q_inp_norm.weight") ||
               !binder.Ok(layer.attn_k_inp_norm, core::GgmlType::kF32, {n_embd},
                          p + "attn_k_inp_norm.weight") ||
               !binder.Ok(layer.attn_v_inp_norm, core::GgmlType::kF32, {n_embd},
                          p + "attn_v_inp_norm.weight") ||
               !binder.OkSinkConv(layer.attn_k_conv_proj,
                                  {n_embd, n_conv * n_head_kv},
                                  p + "attn_k_conv_proj.weight") ||
               !binder.OkSinkConv(layer.attn_v_conv_proj,
                                  {n_embd, n_conv * n_head_kv},
                                  p + "attn_v_conv_proj.weight")) {
      return std::nullopt;
    }
    if (layer.has_block_mix) {
      const std::uint64_t mix_columns = layer.is_swa ? 1U : 3U;
      if (!binder.Ok(layer.attn_res_query, core::GgmlType::kF32,
                     {n_embd, mix_columns}, p + "attn_res_query.weight")) {
        return std::nullopt;
      }
    }
    if (!binder.Ok(layer.ffn_res_query, core::GgmlType::kF32, {n_embd},
                   p + "ffn_res_query.weight") ||
        !binder.Ok(layer.ffn_norm, core::GgmlType::kF32, {n_embd},
                   p + "ffn_norm.weight") ||
        !binder.Ok(layer.ffn_gate_inp, core::GgmlType::kF32, {n_embd, n_expert},
                   p + "ffn_gate_inp.weight") ||
        !binder.Ok(layer.exp_probs_b, core::GgmlType::kF32, {n_expert},
                   p + "exp_probs_b.bias") ||
        !binder.OkExpert(layer.ffn_gate_up_exps,
                         {n_embd, 2 * n_ff_exp, n_expert},
                         p + "ffn_gate_up_exps.weight") ||
        !binder.OkExpert(layer.ffn_down_exps, {n_ff_exp, n_embd, n_expert},
                         p + "ffn_down_exps.weight") ||
        !binder.OkExpertPair(layer.ffn_gate_up_exps, layer.ffn_down_exps, p)) {
      return std::nullopt;
    }
    // A stock file's per-expert output scales, when the file carries them.
    if ((!layer.ffn_gate_up_exps_scale.empty() &&
         !binder.Ok(layer.ffn_gate_up_exps_scale, core::GgmlType::kF32,
                    {n_expert}, p + "ffn_gate_up_exps.scale")) ||
        (!layer.ffn_down_exps_scale.empty() &&
         !binder.Ok(layer.ffn_down_exps_scale, core::GgmlType::kF32, {n_expert},
                    p + "ffn_down_exps.scale"))) {
      return std::nullopt;
    }
  }
  if (!binder.ok()) {
    return std::nullopt;
  }

  // The re-entered core: one control set per physical layer inside it, shared
  // by every pass. Index order q, k, v, ffn.
  constexpr std::array<std::string_view, 4> kCtrlNames{"q", "k", "v", "ffn"};
  weights.loop_layers.resize(config.loop_end - config.loop_start);
  for (std::uint32_t i = config.loop_start; i < config.loop_end; ++i) {
    Inkling2LoopLayerWeights& loop = weights.loop_layers[i - config.loop_start];
    loop.index = i;
    const std::string p = "blk." + std::to_string(i) + ".";
    loop.msg_query = ExtractTensorRef(reader, p + "loop_msg_query.weight");
    if (!binder.Ok(loop.msg_query, core::GgmlType::kF32, {n_embd, 4},
                   p + "loop_msg_query.weight")) {
      return std::nullopt;
    }
    for (std::size_t c = 0; c < kCtrlNames.size(); ++c) {
      const std::string stem =
          p + "loop_" + std::string(kCtrlNames[c]) + "_ctrl_";
      loop.ctrl_down[c] = ExtractTensorRef(reader, stem + "down.weight");
      loop.ctrl_gain[c] = ExtractTensorRef(reader, stem + "gain.weight");
      loop.ctrl_forget[c] = ExtractTensorRef(reader, stem + "forget.weight");
      if (!binder.Ok(loop.ctrl_down[c], core::GgmlType::kF32,
                     {2 * n_embd, rank}, stem + "down.weight") ||
          !binder.Ok(loop.ctrl_gain[c], core::GgmlType::kF32, {rank, n_embd},
                     stem + "gain.weight") ||
          !binder.Ok(loop.ctrl_forget[c], core::GgmlType::kF32, {rank, n_embd},
                     stem + "forget.weight")) {
        return std::nullopt;
      }
    }
  }
  if (!binder.ok()) {
    return std::nullopt;
  }

  // Nothing else may be in the file: an unexpected tensor would silently ride
  // along unused, and a bound tensor the file does not carry would be a bug in
  // this binder rather than in the file.
  for (const auto& tensor : reader.GetTensors()) {
    if (bound.find(tensor.name) == bound.end()) {
      return fail("unexpected tensor " + std::string(tensor.name) +
                  " in an inkling2_loop file");
    }
  }
  if (bound.size() != reader.GetTensorCount()) {
    return fail("inkling2_loop tensor count " +
                std::to_string(reader.GetTensorCount()) + " but bound " +
                std::to_string(bound.size()));
  }

  return weights;
}

}  // namespace superroc::models
