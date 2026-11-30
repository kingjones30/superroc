// Inkling 2: bind the ggml-org IQ4_NL GGUF through GgufReader,
// ExtractModelConfig and Inkling2ModelWeights::LoadFromGguf. Asserts the
// config, the exact type and shape of every tensor, and that the file holds
// nothing else. Exits 77 (SKIP) when the GGUF is absent.

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/model_config.hpp"
#include "src/models/inkling2/inkling2_weights.hpp"

namespace {

namespace fs = std::filesystem;

void Fail(const std::string& msg) {
  std::cerr << "FAIL inkling2_bind_test: " << msg << "\n";
  std::exit(1);
}

void Expect(bool ok, const std::string& msg) {
  if (!ok) {
    Fail(msg);
  }
}

const superroc::core::GgufTensorInfo* Require(
    const superroc::core::GgufReader& reader, const std::string& name) {
  const auto* t = reader.FindTensor(name);
  if (t == nullptr) {
    Fail("missing tensor " + name);
  }
  return t;
}

void ExpectDims(const superroc::core::GgufTensorInfo& t,
                const std::vector<std::uint64_t>& dims) {
  if (t.dimensions != dims) {
    std::string got(t.name);
    got += " dims {";
    for (std::size_t i = 0; i < t.dimensions.size(); ++i) {
      if (i) {
        got += ",";
      }
      got += std::to_string(t.dimensions[i]);
    }
    got += "} expected {";
    for (std::size_t i = 0; i < dims.size(); ++i) {
      if (i) {
        got += ",";
      }
      got += std::to_string(dims[i]);
    }
    Fail(got + "}");
  }
}

void ExpectType(const superroc::core::GgufTensorInfo& t,
                superroc::core::GgmlType ty) {
  if (t.type != ty) {
    Fail(std::string(t.name) + " type " +
         std::string(superroc::core::ToString(t.type)) + " expected " +
         std::string(superroc::core::ToString(ty)));
  }
}

}  // namespace

int main() {
  const char* gguf_env = std::getenv("SUPERROC_INK_GGUF");
  fs::path gguf;
  if (gguf_env != nullptr && gguf_env[0] != '\0') {
    gguf = fs::path(gguf_env);
  } else if (const char* home = std::getenv("HOME");
             home != nullptr && home[0] != '\0') {
    gguf = fs::path(home) / "models" / "inkling2-mini" /
           "Inkling-2-Mini-IQ4_NL.gguf";
  }
  if (gguf.empty() || !fs::exists(gguf)) {
    std::cout << "SKIP inkling2_bind_test: GGUF is absent\n";
    return 77;
  }

  std::string error;
  const auto reader = superroc::core::GgufReader::OpenFile(gguf, &error);
  Expect(reader != nullptr, "open GGUF: " + error);
  const auto cfg_opt = reader->ExtractModelConfig(&error);
  Expect(cfg_opt.has_value(), "ExtractModelConfig: " + error);
  const auto& cfg = *cfg_opt;

  Expect(cfg.architecture == "inkling2_loop", "arch inkling2_loop");
  Expect(cfg.inkling2, "inkling2 flag");
  Expect(cfg.attn_sinks, "attn_sinks");
  Expect(cfg.moe_sigmoid_bias, "moe_sigmoid_bias");
  Expect(cfg.num_layers == 24, "24 physical layers");
  Expect(cfg.hidden_size == 2304, "hidden 2304");
  Expect(cfg.intermediate_size == 1152, "ff 1152");
  Expect(cfg.num_attention_heads == 24, "24 heads");
  Expect(cfg.num_key_value_heads == 8, "8 kv heads");
  Expect(cfg.head_dim == 128, "head_dim 128");
  Expect(cfg.rotary_dim == 0, "rotary_dim 0 (no RoPE)");
  Expect(cfg.swa_window == 1024, "window 1024");
  Expect(cfg.context_length == 1048576, "context 1048576");
  Expect(cfg.expert_count == 128, "128 experts");
  Expect(cfg.expert_used_count == 8, "top-8");
  Expect(cfg.expert_feed_forward_length == 1152, "expert ff 1152");
  Expect(cfg.expert_shared_feed_forward_length == 0, "no shared expert");
  Expect(cfg.vocab_size == 201024, "padded vocab 201024");
  Expect(cfg.vocab_size_unpadded == 200058, "real vocab 200058");
  Expect(cfg.relative_dims == 16, "16 relative dims");
  Expect(cfg.relative_extent == 1024, "relative extent 1024");
  Expect(cfg.relative_clip == 8.0F, "relative clip 8.0");
  Expect(cfg.qk_clip > 22.62F && cfg.qk_clip < 22.63F, "qk clip 22.627");
  Expect(cfg.log_scale_alpha > 0.099F && cfg.log_scale_alpha < 0.101F,
         "log_scale_alpha 0.1");
  Expect(cfg.log_scale_floor == 8192.0F, "log_scale_floor 8192");
  Expect(cfg.conv_width == 4, "conv width 4");
  Expect(cfg.expert_weights_scale == 8.0F, "expert weights scale 8.0");
  Expect(cfg.situ_beta == 4.0F, "SITU beta 4.0");
  Expect(cfg.situ_linear_beta == 25.0F, "SITU linear beta 25.0");
  Expect(cfg.mix_block_size == 6, "mix block 6");
  Expect(cfg.final_softcap == 30.0F, "final softcap 30");
  Expect(cfg.loop_start == 6, "loop start 6");
  Expect(cfg.loop_end == 18, "loop end 18");
  Expect(cfg.loop_count == 3, "loop count 3");
  Expect(cfg.loop_gate_rank == 64, "loop gate rank 64");
  Expect(!cfg.loop_varying, "loop not varying");
  Expect(cfg.LoopSlotCount() == 48, "48 cache slots");
  Expect(cfg.LoopPhysicalLayer(23) == 23, "slot 23 stays physical");
  Expect(cfg.LoopPhysicalLayer(24) == 6, "slot 24 re-enters layer 6");
  Expect(cfg.LoopPhysicalLayer(47) == 17, "slot 47 runs layer 17");
  Expect(cfg.IsValidQwen(), "IsValidQwen");

  std::uint32_t n_full = 0;
  for (std::uint32_t i = 0; i < cfg.num_layers; ++i) {
    if (!cfg.LayerIsInklingSwa(i)) {
      ++n_full;
    }
  }
  Expect(n_full == 4, "4 full-attention layers, got " + std::to_string(n_full));
  for (const std::uint32_t layer : {5U, 11U, 17U, 23U}) {
    Expect(!cfg.LayerIsInklingSwa(layer),
           "layer " + std::to_string(layer) + " is full attention");
  }

  using superroc::core::GgmlType;
  constexpr std::uint64_t kEmbd = 2304;
  constexpr std::uint64_t kAttn = 3072;    // 24 heads x 128
  constexpr std::uint64_t kKv = 1024;      // 8 kv heads x 128
  constexpr std::uint64_t kRel = 16 * 24;  // 16 relative dims x 24 heads
  constexpr std::uint64_t kConv = 4;       // shortconv.l_cache

  ExpectDims(*Require(*reader, "token_embd.weight"), {kEmbd, 201024});
  ExpectType(*Require(*reader, "token_embd.weight"), GgmlType::kQ8_0);
  ExpectDims(*Require(*reader, "token_embd_norm.weight"), {kEmbd});
  ExpectType(*Require(*reader, "token_embd_norm.weight"), GgmlType::kF32);
  ExpectDims(*Require(*reader, "output.weight"), {kEmbd, 201024});
  ExpectType(*Require(*reader, "output.weight"), GgmlType::kQ8_0);
  ExpectDims(*Require(*reader, "output_norm.weight"), {kEmbd});
  ExpectType(*Require(*reader, "output_norm.weight"), GgmlType::kF32);
  ExpectDims(*Require(*reader, "output_res_query.weight"), {kEmbd});
  ExpectType(*Require(*reader, "output_res_query.weight"), GgmlType::kF32);

  for (std::uint32_t i = 0; i < 24; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    ExpectDims(*Require(*reader, p + "attn_q.weight"), {kEmbd, kAttn});
    ExpectType(*Require(*reader, p + "attn_q.weight"), GgmlType::kQ8_0);
    ExpectDims(*Require(*reader, p + "attn_k.weight"), {kEmbd, kKv});
    ExpectType(*Require(*reader, p + "attn_k.weight"), GgmlType::kQ8_0);
    ExpectDims(*Require(*reader, p + "attn_v.weight"), {kEmbd, kKv});
    ExpectType(*Require(*reader, p + "attn_v.weight"), GgmlType::kQ8_0);
    ExpectDims(*Require(*reader, p + "attn_output.weight"), {kAttn, kEmbd});
    ExpectType(*Require(*reader, p + "attn_output.weight"), GgmlType::kQ8_0);
    ExpectDims(*Require(*reader, p + "attn_gate.weight"), {kEmbd, kAttn});
    ExpectType(*Require(*reader, p + "attn_gate.weight"), GgmlType::kQ8_0);
    ExpectDims(*Require(*reader, p + "attn_q_clip.weight"), {128, 24});
    ExpectType(*Require(*reader, p + "attn_q_clip.weight"), GgmlType::kF32);
    ExpectDims(*Require(*reader, p + "attn_sink_proj.weight"), {kEmbd, 24});
    ExpectType(*Require(*reader, p + "attn_sink_proj.weight"), GgmlType::kQ8_0);
    ExpectDims(*Require(*reader, p + "attn_rel.weight"), {kEmbd, kRel});
    ExpectType(*Require(*reader, p + "attn_rel.weight"), GgmlType::kQ8_0);
    ExpectDims(*Require(*reader, p + "attn_rel_bias.weight"), {16, 1024});
    ExpectType(*Require(*reader, p + "attn_rel_bias.weight"), GgmlType::kF32);
    ExpectDims(*Require(*reader, p + "attn_rel_clip.weight"), {16, 24});
    ExpectType(*Require(*reader, p + "attn_rel_clip.weight"), GgmlType::kF32);
    ExpectDims(*Require(*reader, p + "attn_k_conv.weight"), {kConv, kKv});
    ExpectType(*Require(*reader, p + "attn_k_conv.weight"), GgmlType::kF32);
    ExpectDims(*Require(*reader, p + "attn_v_conv.weight"), {kConv, kKv});
    ExpectType(*Require(*reader, p + "attn_v_conv.weight"), GgmlType::kF32);
    ExpectDims(*Require(*reader, p + "attn_post_conv.weight"), {kConv, kEmbd});
    ExpectType(*Require(*reader, p + "attn_post_conv.weight"), GgmlType::kF32);
    ExpectDims(*Require(*reader, p + "ffn_post_conv.weight"), {kConv, kEmbd});
    ExpectType(*Require(*reader, p + "ffn_post_conv.weight"), GgmlType::kF32);
    ExpectDims(*Require(*reader, p + "ffn_res_query.weight"), {kEmbd});
    ExpectType(*Require(*reader, p + "ffn_res_query.weight"), GgmlType::kF32);
    ExpectDims(*Require(*reader, p + "ffn_norm.weight"), {kEmbd});
    ExpectType(*Require(*reader, p + "ffn_norm.weight"), GgmlType::kF32);
    ExpectDims(*Require(*reader, p + "ffn_gate_inp.weight"), {kEmbd, 128});
    ExpectType(*Require(*reader, p + "ffn_gate_inp.weight"), GgmlType::kF32);
    ExpectDims(*Require(*reader, p + "exp_probs_b.bias"), {128});
    ExpectType(*Require(*reader, p + "exp_probs_b.bias"), GgmlType::kF32);

    const bool is_swa = cfg.LayerIsInklingSwa(i);
    if (is_swa) {
      ExpectDims(*Require(*reader, p + "attn_norm.weight"), {kEmbd});
      ExpectType(*Require(*reader, p + "attn_norm.weight"), GgmlType::kF32);
    } else {
      for (const char* name :
           {"attn_q_inp_norm.weight", "attn_k_inp_norm.weight",
            "attn_v_inp_norm.weight"}) {
        ExpectDims(*Require(*reader, p + name), {kEmbd});
        ExpectType(*Require(*reader, p + name), GgmlType::kF32);
      }
      for (const char* name :
           {"attn_k_conv_proj.weight", "attn_v_conv_proj.weight"}) {
        ExpectDims(*Require(*reader, p + name), {kEmbd, kConv * 8});
        ExpectType(*Require(*reader, p + name), GgmlType::kQ8_0);
      }
    }
    if (i > 0) {
      // The SWA layers ship the single-column query as a rank-1 tensor: ggml
      // omits trailing axes of extent 1.
      ExpectDims(*Require(*reader, p + "attn_res_query.weight"),
                 is_swa ? std::vector<std::uint64_t>{kEmbd}
                        : std::vector<std::uint64_t>{kEmbd, 3U});
      ExpectType(*Require(*reader, p + "attn_res_query.weight"),
                 GgmlType::kF32);
    } else {
      Expect(reader->FindTensor(p + "attn_res_query.weight") == nullptr,
             "layer 0 has no attn_res_query");
    }

    // The experts: IQ4_NL in layers 0-19, Q8_0 in 20-23 (ggml-org file).
    const GgmlType expert_type = i < 20 ? GgmlType::kIQ4_NL : GgmlType::kQ8_0;
    ExpectDims(*Require(*reader, p + "ffn_gate_up_exps.weight"),
               {kEmbd, 2304, 128});
    ExpectType(*Require(*reader, p + "ffn_gate_up_exps.weight"), expert_type);
    ExpectDims(*Require(*reader, p + "ffn_down_exps.weight"),
               {1152, kEmbd, 128});
    ExpectType(*Require(*reader, p + "ffn_down_exps.weight"), expert_type);
  }

  for (std::uint32_t i = 6; i < 18; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    ExpectDims(*Require(*reader, p + "loop_msg_query.weight"), {kEmbd, 4});
    ExpectType(*Require(*reader, p + "loop_msg_query.weight"), GgmlType::kF32);
    for (const char* ctrl : {"q", "k", "v", "ffn"}) {
      const std::string stem = p + "loop_" + ctrl + "_ctrl_";
      ExpectDims(*Require(*reader, stem + "down.weight"), {4608, 64});
      ExpectType(*Require(*reader, stem + "down.weight"), GgmlType::kF32);
      ExpectDims(*Require(*reader, stem + "gain.weight"), {64, kEmbd});
      ExpectType(*Require(*reader, stem + "gain.weight"), GgmlType::kF32);
      ExpectDims(*Require(*reader, stem + "forget.weight"), {64, kEmbd});
      ExpectType(*Require(*reader, stem + "forget.weight"), GgmlType::kF32);
    }
  }

  Expect(reader->GetTensorCount() == 704,
         "tensor count " + std::to_string(reader->GetTensorCount()));

  std::map<std::string, std::uint64_t> bytes;
  std::map<std::string, std::uint64_t> count;
  for (const auto& t : reader->GetTensors()) {
    const std::string ty{superroc::core::ToString(t.type)};
    bytes[ty] += t.size_bytes;
    count[ty] += 1;
  }
  std::cout << "inkling2_bind_test tensors=" << reader->GetTensorCount()
            << " layers=24 slots=48 swa=20 full=4 window=1024 experts=128x8\n";
  for (const auto& [ty, n] : count) {
    std::cout << "type " << ty << " tensors=" << n << " bytes=" << bytes[ty]
              << "\n";
  }

  const auto weights_opt =
      superroc::models::Inkling2ModelWeights::LoadFromGguf(*reader, &error);
  Expect(weights_opt.has_value(), "LoadFromGguf: " + error);
  const auto& weights = *weights_opt;
  Expect(weights.layers.size() == 24, "LoadFromGguf 24 layers");
  Expect(weights.loop_layers.size() == 12, "LoadFromGguf 12 loop layers");
  for (std::uint32_t i = 0; i < 24; ++i) {
    const auto& layer = weights.layers[i];
    Expect(layer.index == i, "layer index");
    Expect(layer.is_swa == cfg.LayerIsInklingSwa(i), "layer is_swa");
    Expect(layer.has_block_mix == (i > 0), "layer has_block_mix");
    Expect(!layer.attn_q.empty() && !layer.attn_gate.empty() &&
               !layer.attn_rel_bias.empty() && !layer.ffn_gate_up_exps.empty(),
           "layer " + std::to_string(i) + " core refs");
    if (layer.is_swa) {
      Expect(!layer.attn_norm.empty(),
             "layer " + std::to_string(i) + " attn_norm");
      Expect(layer.attn_q_inp_norm.empty() && layer.attn_k_conv_proj.empty(),
             "layer " + std::to_string(i) + " has no full-layer norms");
    } else {
      Expect(layer.attn_norm.empty(),
             "layer " + std::to_string(i) + " has no attn_norm");
      Expect(!layer.attn_q_inp_norm.empty() && !layer.attn_k_inp_norm.empty() &&
                 !layer.attn_v_inp_norm.empty() &&
                 !layer.attn_k_conv_proj.empty() &&
                 !layer.attn_v_conv_proj.empty(),
             "layer " + std::to_string(i) + " full-layer norms");
    }
    if (i > 0) {
      Expect(!layer.attn_res_query.empty(),
             "layer " + std::to_string(i) + " attn_res_query");
    } else {
      Expect(layer.attn_res_query.empty(), "layer 0 has no attn_res_query");
    }
  }
  for (std::uint32_t i = 0; i < 12; ++i) {
    const auto& loop = weights.loop_layers[i];
    Expect(loop.index == 6 + i, "loop index");
    Expect(!loop.msg_query.empty(), "loop msg_query");
    for (const auto& down : loop.ctrl_down) {
      Expect(!down.empty(), "loop ctrl_down");
    }
    for (const auto& gain : loop.ctrl_gain) {
      Expect(!gain.empty(), "loop ctrl_gain");
    }
    for (const auto& forget : loop.ctrl_forget) {
      Expect(!forget.empty(), "loop ctrl_forget");
    }
  }

  std::cout << "LoadFromGguf ok layers=24 loop_layers=12 swa=20 full=4 "
               "res_query=1-23\n";
  std::cout << "PASS inkling2_bind_test\n";
  return 0;
}
