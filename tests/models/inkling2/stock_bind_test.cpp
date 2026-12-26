// Inkling stock bind: a tiny synthetic two-layer file with the stock
// expert mix (NVFP4 and Q5_K gate/up, NVFP4 and Q8_0 down, one scale per
// expert tensor) and the stock BF16 attention projections
// (attn_sink_proj on every layer, attn_k/v_conv_proj on full layers).
// Binds through Inkling2ModelWeights::LoadFromGguf and checks the bound
// types; a second build with those three tensors as Q4_K must be refused
// with a message that names the tensor and its type.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/inkling2/inkling2_weights.hpp"

namespace {

using Metadata =
    std::map<std::string, std::variant<std::uint32_t, float, std::string, bool,
                                       std::vector<std::uint64_t>>>;

struct TensorSpec {
  std::string name;
  superroc::core::GgmlType type;
  std::vector<std::uint64_t> dims;
};

int g_failures = 0;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++g_failures;
  }
}

std::vector<std::uint8_t> BuildGguf(const Metadata& fields,
                                    const std::vector<TensorSpec>& tensors) {
  std::vector<std::uint8_t> bytes;
  const auto pod = [&]<class T>(T value) {
    const auto begin = bytes.size();
    bytes.resize(begin + sizeof(value));
    std::memcpy(bytes.data() + begin, &value, sizeof(value));
  };
  const auto text = [&](const std::string& value) {
    pod(static_cast<std::uint64_t>(value.size()));
    bytes.insert(bytes.end(), value.begin(), value.end());
  };
  pod(std::uint32_t{0x46554747});
  pod(std::uint32_t{3});
  pod(static_cast<std::uint64_t>(tensors.size()));
  pod(static_cast<std::uint64_t>(fields.size()));
  for (const auto& [key, value] : fields) {
    text(key);
    std::visit(
        [&](const auto& item) {
          using T = std::decay_t<decltype(item)>;
          if constexpr (std::is_same_v<T, std::uint32_t>) {
            pod(std::uint32_t{4});
            pod(item);
          } else if constexpr (std::is_same_v<T, float>) {
            pod(std::uint32_t{6});
            pod(item);
          } else if constexpr (std::is_same_v<T, std::string>) {
            pod(std::uint32_t{8});
            text(item);
          } else if constexpr (std::is_same_v<T, bool>) {
            pod(std::uint32_t{7});
            pod(static_cast<std::uint8_t>(item ? 1 : 0));
          } else {
            pod(std::uint32_t{9});
            pod(std::uint32_t{10});
            pod(static_cast<std::uint64_t>(item.size()));
            for (const auto entry : item) {
              pod(entry);
            }
          }
        },
        value);
  }
  std::uint64_t offset = 0;
  for (const auto& spec : tensors) {
    text(spec.name);
    pod(static_cast<std::uint32_t>(spec.dims.size()));
    for (const auto d : spec.dims) {
      pod(d);
    }
    pod(static_cast<std::uint32_t>(spec.type));
    pod(offset);
    std::size_t elements = 1;
    for (const auto d : spec.dims) {
      elements *= static_cast<std::size_t>(d);
    }
    const std::size_t size =
        superroc::quant::EncodedSizeBytes(spec.type, elements);
    offset = (offset + size + 31) / 32 * 32;
  }
  bytes.resize((bytes.size() + 31) / 32 * 32);
  bytes.resize(bytes.size() + offset);
  return bytes;
}

void Vec(std::vector<TensorSpec>* out, const std::string& name, std::uint64_t n,
         superroc::core::GgmlType type) {
  out->push_back({name, type, {n}});
}

void Mat(std::vector<TensorSpec>* out, const std::string& name,
         std::uint64_t cols, std::uint64_t rows,
         superroc::core::GgmlType type) {
  out->push_back({name, type, {cols, rows}});
}

void Exp(std::vector<TensorSpec>* out, const std::string& name,
         std::uint64_t cols, std::uint64_t rows, std::uint64_t experts,
         superroc::core::GgmlType type) {
  out->push_back({name, type, {cols, rows, experts}});
}

constexpr std::uint64_t kH = 256;
constexpr std::uint64_t kV = 64;
constexpr std::uint64_t kNh = 4;
constexpr std::uint64_t kKv = 2;
constexpr std::uint64_t kHd = 32;
constexpr std::uint64_t kRel = 32;
constexpr std::uint64_t kRelDim = 8;
constexpr std::uint64_t kConv = 4;
constexpr std::uint64_t kE = 4;
constexpr std::uint64_t kFf = 128;
constexpr std::uint64_t kRank = 8;
constexpr std::uint64_t kSwa = 64;

Metadata StockFields() {
  Metadata fields;
  fields["general.architecture"] = std::string("inkling2_loop");
  fields["inkling2_loop.block_count"] = std::uint32_t{2};
  fields["inkling2_loop.embedding_length"] = std::uint32_t{kH};
  fields["inkling2_loop.feed_forward_length"] = std::uint32_t{512};
  fields["inkling2_loop.expert_count"] = std::uint32_t{kE};
  fields["inkling2_loop.expert_used_count"] = std::uint32_t{2};
  fields["inkling2_loop.expert_feed_forward_length"] = std::uint32_t{kFf};
  fields["inkling2_loop.expert_shared_feed_forward_length"] = std::uint32_t{0};
  fields["inkling2_loop.attention.head_count"] =
      std::vector<std::uint64_t>{kNh, kNh};
  fields["inkling2_loop.attention.head_count_kv"] =
      std::vector<std::uint64_t>{kKv, kKv};
  fields["inkling2_loop.attention.key_length"] = std::uint32_t{kHd};
  fields["inkling2_loop.attention.value_length"] = std::uint32_t{kHd};
  fields["inkling2_loop.attention.key_length_swa"] = std::uint32_t{kHd};
  fields["inkling2_loop.attention.value_length_swa"] = std::uint32_t{kHd};
  fields["inkling2_loop.attention.layer_norm_rms_epsilon"] = 1e-5F;
  fields["inkling2_loop.attention.sliding_window"] = std::uint32_t{kSwa};
  fields["inkling2_loop.attention.sliding_window_pattern"] =
      std::vector<std::uint64_t>{1, 0};
  fields["inkling2_loop.attention.relative_length"] = std::uint32_t{kRelDim};
  fields["inkling2_loop.attention.relative_extent"] = std::uint32_t{64};
  fields["inkling2_loop.attention.relative_clip"] = 8.0F;
  fields["inkling2_loop.rope.dimension_count"] = std::uint32_t{0};
  fields["inkling2_loop.attention.qk_clip"] = 22.627F;
  fields["inkling2_loop.attention.log_scale_alpha"] = 0.1F;
  fields["inkling2_loop.attention.log_scale_floor"] = 8192.0F;
  fields["inkling2_loop.vocab_size_unpadded"] = std::uint32_t{60};
  fields["inkling2_loop.vocab_size"] = std::uint32_t{kV};
  fields["inkling2_loop.context_length"] = std::uint32_t{128};
  fields["inkling2_loop.shortconv.l_cache"] = std::uint32_t{kConv};
  fields["inkling2_loop.expert_weights_scale"] = 8.0F;
  fields["inkling2_loop.activation.situ_beta"] = 4.0F;
  fields["inkling2_loop.activation.situ_linear_beta"] = 25.0F;
  fields["inkling2_loop.attn_res.block_size"] = std::uint32_t{1};
  fields["inkling2_loop.final_logit_softcapping"] = 30.0F;
  fields["inkling2_loop.loop.start"] = std::uint32_t{1};
  fields["inkling2_loop.loop.end"] = std::uint32_t{2};
  fields["inkling2_loop.loop.count"] = std::uint32_t{2};
  fields["inkling2_loop.loop.gate_rank"] = std::uint32_t{kRank};
  return fields;
}

// The stock attention projections (sink on every layer, conv-tap
// projections on full layers) in `proj_type`: BF16 for the stock file,
// Q4_K for the refusal case.
std::vector<TensorSpec> StockTensors(
    superroc::core::GgmlType proj_type,
    superroc::core::GgmlType down0 = superroc::core::GgmlType::kQ8_0) {
  using superroc::core::GgmlType;
  std::vector<TensorSpec> tensors;
  Mat(&tensors, "token_embd.weight", kH, kV, GgmlType::kQ8_0);
  Vec(&tensors, "token_embd_norm.weight", kH, GgmlType::kF32);
  Mat(&tensors, "output.weight", kH, kV, GgmlType::kQ8_0);
  Vec(&tensors, "output_norm.weight", kH, GgmlType::kF32);
  Vec(&tensors, "output_res_query.weight", kH, GgmlType::kF32);
  for (std::uint64_t layer = 0; layer < 2; ++layer) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    const bool swa = layer == 0;
    Mat(&tensors, p + "attn_q.weight", kH, kNh * kHd, GgmlType::kQ8_0);
    Mat(&tensors, p + "attn_k.weight", kH, kKv * kHd, GgmlType::kQ8_0);
    Mat(&tensors, p + "attn_v.weight", kH, kKv * kHd, GgmlType::kQ8_0);
    Mat(&tensors, p + "attn_output.weight", kNh * kHd, kH, GgmlType::kQ8_0);
    Mat(&tensors, p + "attn_gate.weight", kH, kNh * kHd, GgmlType::kQ8_0);
    Mat(&tensors, p + "attn_q_clip.weight", kHd, kNh, GgmlType::kF32);
    Mat(&tensors, p + "attn_sink_proj.weight", kH, kNh, proj_type);
    Mat(&tensors, p + "attn_rel.weight", kH, kRel, GgmlType::kQ8_0);
    Mat(&tensors, p + "attn_rel_bias.weight", kRelDim, kSwa, GgmlType::kF32);
    Mat(&tensors, p + "attn_rel_clip.weight", kRelDim, kNh, GgmlType::kF32);
    Mat(&tensors, p + "attn_k_conv.weight", kConv, kKv * kHd, GgmlType::kF32);
    Mat(&tensors, p + "attn_v_conv.weight", kConv, kKv * kHd, GgmlType::kF32);
    Mat(&tensors, p + "attn_post_conv.weight", kConv, kH, GgmlType::kF32);
    Mat(&tensors, p + "ffn_post_conv.weight", kConv, kH, GgmlType::kF32);
    if (swa) {
      Vec(&tensors, p + "attn_norm.weight", kH, GgmlType::kF32);
    } else {
      Vec(&tensors, p + "attn_q_inp_norm.weight", kH, GgmlType::kF32);
      Vec(&tensors, p + "attn_k_inp_norm.weight", kH, GgmlType::kF32);
      Vec(&tensors, p + "attn_v_inp_norm.weight", kH, GgmlType::kF32);
      Mat(&tensors, p + "attn_k_conv_proj.weight", kH, kConv * kKv, proj_type);
      Mat(&tensors, p + "attn_v_conv_proj.weight", kH, kConv * kKv, proj_type);
      Mat(&tensors, p + "attn_res_query.weight", kH, 3, GgmlType::kF32);
    }
    Vec(&tensors, p + "ffn_res_query.weight", kH, GgmlType::kF32);
    Vec(&tensors, p + "ffn_norm.weight", kH, GgmlType::kF32);
    Mat(&tensors, p + "ffn_gate_inp.weight", kH, kE, GgmlType::kF32);
    Vec(&tensors, p + "exp_probs_b.bias", kE, GgmlType::kF32);
    if (swa) {
      Exp(&tensors, p + "ffn_gate_up_exps.weight", kH, 2 * kFf, kE,
          GgmlType::kNVFP4);
      Exp(&tensors, p + "ffn_down_exps.weight", kFf, kH, kE, down0);
    } else {
      Exp(&tensors, p + "ffn_gate_up_exps.weight", kH, 2 * kFf, kE,
          GgmlType::kQ5_K);
      Exp(&tensors, p + "ffn_down_exps.weight", kFf, kH, kE, GgmlType::kNVFP4);
    }
    Vec(&tensors, p + "ffn_gate_up_exps.scale", kE, GgmlType::kF32);
    Vec(&tensors, p + "ffn_down_exps.scale", kE, GgmlType::kF32);
  }
  // Loop block (start=1, end=2): one block.
  Mat(&tensors, "blk.1.loop_msg_query.weight", kH, kNh, GgmlType::kF32);
  for (const char* ctrl : {"q", "k", "v", "ffn"}) {
    const std::string stem = "blk.1.loop_" + std::string(ctrl) + "_ctrl_";
    Mat(&tensors, stem + "down.weight", 2 * kH, kRank, GgmlType::kF32);
    Mat(&tensors, stem + "gain.weight", kRank, kH, GgmlType::kF32);
    Mat(&tensors, stem + "forget.weight", kRank, kH, GgmlType::kF32);
  }
  return tensors;
}

}  // namespace

int main() {
  using superroc::core::GgmlType;
  using superroc::models::Inkling2ModelWeights;

  const Metadata fields = StockFields();

  // The stock file: BF16 sink/conv-tap projections bind.
  {
    const std::vector<TensorSpec> tensors = StockTensors(GgmlType::kBF16);
    const auto bytes = BuildGguf(fields, tensors);
    std::string error;
    const auto reader = superroc::core::GgufReader::OpenMemory(
        bytes.data(), bytes.size(), &error);
    Check(reader != nullptr, "open synthetic stock file: " + error);
    if (reader == nullptr) {
      std::cerr << g_failures << " failure(s)\n";
      return EXIT_FAILURE;
    }

    const auto weights = Inkling2ModelWeights::LoadFromGguf(*reader, &error);
    Check(weights.has_value(), "bind stock mix: " + error);
    if (weights.has_value()) {
      // Load fails on any missing or unexpected tensor, so success binds
      // every tensor exactly once; the count cross-checks the writer.
      Check(reader->GetTensorCount() == tensors.size(), "tensor count");
      Check(weights->layers.size() == 2, "two layers");
      if (weights->layers.size() == 2) {
        const auto& l0 = weights->layers[0];
        const auto& l1 = weights->layers[1];
        Check(l0.ffn_gate_up_exps.type == GgmlType::kNVFP4,
              "layer 0 gate/up NVFP4");
        Check(l0.ffn_down_exps.type == GgmlType::kQ8_0, "layer 0 down Q8_0");
        Check(l1.ffn_gate_up_exps.type == GgmlType::kQ5_K,
              "layer 1 gate/up Q5_K");
        Check(l1.ffn_down_exps.type == GgmlType::kNVFP4, "layer 1 down NVFP4");
        Check(!l0.ffn_gate_up_exps_scale.empty() &&
                  l0.ffn_gate_up_exps_scale.type == GgmlType::kF32,
              "layer 0 gate/up scale bound");
        Check(!l1.ffn_down_exps_scale.empty() &&
                  l1.ffn_down_exps_scale.type == GgmlType::kF32,
              "layer 1 down scale bound");
        Check(l0.attn_sink_proj.type == GgmlType::kBF16, "layer 0 sink BF16");
        Check(l1.attn_sink_proj.type == GgmlType::kBF16, "layer 1 sink BF16");
        Check(l1.attn_k_conv_proj.type == GgmlType::kBF16,
              "layer 1 k conv proj BF16");
        Check(l1.attn_v_conv_proj.type == GgmlType::kBF16,
              "layer 1 v conv proj BF16");
        Check(weights->loop_layers.size() == 1, "one loop block");
      }
    }
  }

  // NVFP4 gate and up experts run on the stock path, which reads Q8_0 down
  // experts (above) but no ROCmFP4: that mix is refused when the file loads.
  {
    const std::vector<TensorSpec> tensors =
        StockTensors(GgmlType::kBF16, GgmlType::kQ4_0_ROCMFP4_FAST);
    const auto bytes = BuildGguf(fields, tensors);
    std::string error;
    const auto reader = superroc::core::GgufReader::OpenMemory(
        bytes.data(), bytes.size(), &error);
    Check(reader != nullptr, "open ROCmFP4 down file: " + error);
    if (reader != nullptr) {
      const auto weights = Inkling2ModelWeights::LoadFromGguf(*reader, &error);
      Check(!weights.has_value(), "ROCmFP4 down behind NVFP4 gate binds");
      Check(error.find("blk.0.ffn_gate_up_exps.weight is NVFP4") !=
                std::string::npos,
            "refusal names both types: " + error);
    }
  }

  // The same file with the three projections as Q4_K is refused, naming
  // the tensor and its type. Layer 0's sink is bound first.
  {
    const std::vector<TensorSpec> tensors = StockTensors(GgmlType::kQ4_K);
    const auto bytes = BuildGguf(fields, tensors);
    std::string error;
    const auto reader = superroc::core::GgufReader::OpenMemory(
        bytes.data(), bytes.size(), &error);
    Check(reader != nullptr, "open Q4_K projection file: " + error);
    if (reader != nullptr) {
      const auto weights = Inkling2ModelWeights::LoadFromGguf(*reader, &error);
      Check(!weights.has_value(), "Q4_K projections bind (must refuse)");
      Check(error.find("blk.0.attn_sink_proj.weight") != std::string::npos,
            "refusal names the tensor: " + error);
      Check(error.find("Q4_K") != std::string::npos,
            "refusal names the type: " + error);
    }
  }

  if (g_failures != 0) {
    std::cerr << g_failures << " failure(s)\n";
    return EXIT_FAILURE;
  }
  std::cout << "stock_bind_test: ALL OK\n";
  return EXIT_SUCCESS;
}
