// NemoChonk stock bind: a tiny synthetic file with the stock type mix and
// no nextn key. Parses with nextn_predict_layers == 0 and binds the MXFP4
// experts, Q8_0 dense matrices and F32 norms.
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
#include "src/models/nemochonk/config.hpp"
#include "src/models/nemochonk/weights.hpp"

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

// GGUF v3 image with `fields` as metadata and one tensor-info entry per
// spec. Payload bytes are zero; nothing here dequantises them.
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

}  // namespace

/// Expert formats in, kernels out. MXFP4 is what every NemoChonk file we know
/// holds: the released ones (with BF16, Q8_0 or ROCmFP4 projections around the
/// experts) and the stock Q4_K_XL and MXFP4 ones. Such a file answers on the
/// shared path as well, so a wrong choice shows only in speed.
void ExpertPathCases() {
  using superroc::core::GgmlType;
  using superroc::models::nemochonk::ExpertPath;
  using superroc::models::nemochonk::ExpertPathFor;
  Check(ExpertPathFor(GgmlType::kMXFP4, GgmlType::kMXFP4) ==
            ExpertPath::kOwnKernels,
        "MXFP4 experts run on this family's own kernels");
  // The own kernels read MXFP4 blocks: no other format may reach them.
  for (const GgmlType type :
       {GgmlType::kNVFP4, GgmlType::kQ8_0, GgmlType::kQ4_0, GgmlType::kQ4_1,
        GgmlType::kQ5_0, GgmlType::kQ5_1, GgmlType::kQ4_K, GgmlType::kQ5_K,
        GgmlType::kQ6_K, GgmlType::kIQ4_NL, GgmlType::kIQ4_XS}) {
    Check(ExpertPathFor(type, type) == ExpertPath::kShared &&
              ExpertPathFor(GgmlType::kMXFP4, type) == ExpertPath::kShared &&
              ExpertPathFor(type, GgmlType::kMXFP4) == ExpertPath::kShared,
          "other served experts run on the shared path");
  }
  for (const GgmlType type :
       {GgmlType::kQ4_0_ROCMFP4, GgmlType::kQ4_0_ROCMFP4_FAST,
        GgmlType::kQ8_0_ROCMFPX, GgmlType::kQ3_K, GgmlType::kF32}) {
    Check(ExpertPathFor(type, type) == ExpertPath::kRefused &&
              ExpertPathFor(GgmlType::kMXFP4, type) == ExpertPath::kRefused &&
              ExpertPathFor(type, GgmlType::kMXFP4) == ExpertPath::kRefused,
          "experts without kernels are refused");
  }
}

int main() {
  using superroc::core::GgmlType;
  using superroc::models::nemochonk::NemoChonkFfnKind;
  using superroc::models::nemochonk::NemoChonkMixerKind;
  using superroc::models::nemochonk::ParseNemoChonkConfig;

  constexpr std::uint64_t kH = 64;
  constexpr std::uint64_t kV = 64;
  constexpr std::uint64_t kS = 2;
  constexpr std::uint64_t kL = 32;
  constexpr std::uint64_t kEf = 32;
  constexpr std::uint64_t kE = 4;

  Metadata fields;
  fields["general.architecture"] = std::string("nemochonk");
  // No nemochonk.nextn_predict_layers key: the stock file has no MTP block.
  fields["nemochonk.block_count"] = std::uint32_t{2};
  fields["nemochonk.context_length"] = std::uint32_t{128};
  fields["nemochonk.embedding_length"] = std::uint32_t{kH};
  fields["nemochonk.vocab_size"] = std::uint32_t{kV};
  fields["nemochonk.attention.head_count"] = std::uint32_t{2};
  fields["nemochonk.attention.key_length"] = std::uint32_t{16};
  fields["nemochonk.attention.value_length"] = std::uint32_t{16};
  fields["nemochonk.rope.freq_base"] = 10000.0F;
  fields["nemochonk.attention.layer_norm_rms_epsilon"] = 1e-5F;
  fields["nemochonk.attention.layer_norm_epsilon"] = 1e-6F;
  fields["nemochonk.expert_count"] = std::uint32_t{kE};
  fields["nemochonk.expert_used_count"] = std::uint32_t{2};
  fields["nemochonk.expert_shared_count"] = std::uint32_t{1};
  fields["nemochonk.expert_gating_func"] = std::uint32_t{2};
  fields["nemochonk.expert_weights_norm"] = true;
  fields["nemochonk.expert_weights_scale"] = 3.16F;
  fields["nemochonk.moe_latent_size"] = std::uint32_t{kL};
  fields["nemochonk.router_bias_space"] = std::string("score");
  fields["nemochonk.attention.indexer.head_count"] = std::uint32_t{2};
  fields["nemochonk.attention.indexer.key_length"] = std::uint32_t{8};
  fields["nemochonk.attention.indexer.top_k"] = std::uint32_t{8};
  fields["nemochonk.ssm.conv_kernel"] = std::uint32_t{4};
  fields["nemochonk.ssm.group_count"] = std::uint32_t{4};
  fields["nemochonk.ssm.state_size"] = std::uint32_t{8};
  fields["nemochonk.ssm.time_step_rank"] = std::uint32_t{2};
  fields["nemochonk.ssm.inner_size"] = std::uint32_t{32};
  fields["nemochonk.hyper_connection.count"] = std::uint32_t{kS};
  fields["tokenizer.ggml.bos_token_id"] = std::uint32_t{1};
  fields["tokenizer.ggml.eos_token_id"] = std::uint32_t{2};
  fields["tokenizer.ggml.unknown_token_id"] = std::uint32_t{0};
  fields["tokenizer.ggml.padding_token_id"] = std::uint32_t{3};
  fields["tokenizer.ggml.add_bos_token"] = true;
  fields["tokenizer.ggml.add_eos_token"] = false;
  fields["nemochonk.feed_forward_length"] = std::vector<std::uint64_t>{64, 0};
  fields["nemochonk.attention.head_count_kv"] =
      std::vector<std::uint64_t>{0, 1};
  fields["nemochonk.expert_feed_forward_length"] =
      std::vector<std::uint64_t>{0, kEf};

  std::vector<TensorSpec> tensors;
  Mat(&tensors, "token_embd.weight", kH, kV, GgmlType::kQ8_0);
  Mat(&tensors, "output.weight", kH, kV, GgmlType::kQ8_0);
  Vec(&tensors, "output_norm.weight", kH, GgmlType::kF32);
  Vec(&tensors, "hc_head_read.weight", kS, GgmlType::kF32);
  // Block 0: GDP + dense.
  const std::string b0 = "blk.0.";
  Vec(&tensors, b0 + "attn_norm.weight", kH, GgmlType::kF32);
  Vec(&tensors, b0 + "hc_attn_read.weight", kS, GgmlType::kF32);
  Vec(&tensors, b0 + "hc_attn_write.weight", kS, GgmlType::kF32);
  Mat(&tensors, b0 + "hc_attn_mix.weight", kS, kS, GgmlType::kF32);
  Mat(&tensors, b0 + "attn_q.weight", kH, 32, GgmlType::kQ8_0);
  Mat(&tensors, b0 + "attn_k.weight", kH, 96, GgmlType::kQ8_0);
  Mat(&tensors, b0 + "attn_v.weight", kH, 96, GgmlType::kQ8_0);
  Mat(&tensors, b0 + "ssm_conv1d.weight", 4, 224, GgmlType::kF32);
  Vec(&tensors, b0 + "ssm_a.weight", 4, GgmlType::kF32);
  Vec(&tensors, b0 + "ssm_dt.bias", 4, GgmlType::kF32);
  Mat(&tensors, b0 + "ssm_alpha.weight", kH, 4, GgmlType::kQ8_0);
  Mat(&tensors, b0 + "ssm_beta.weight", kH, 12, GgmlType::kQ8_0);
  Mat(&tensors, b0 + "attn_gate.weight", kH, 32, GgmlType::kQ8_0);
  Mat(&tensors, b0 + "attn_output.weight", 32, kH, GgmlType::kQ8_0);
  Vec(&tensors, b0 + "ssm_norm.weight", 32, GgmlType::kF32);
  Vec(&tensors, b0 + "hc_ffn_read.weight", kS, GgmlType::kF32);
  Vec(&tensors, b0 + "hc_ffn_write.weight", kS, GgmlType::kF32);
  Mat(&tensors, b0 + "hc_ffn_mix.weight", kS, kS, GgmlType::kF32);
  Vec(&tensors, b0 + "ffn_norm.weight", kH, GgmlType::kF32);
  Mat(&tensors, b0 + "ffn_up.weight", kH, 64, GgmlType::kQ8_0);
  Mat(&tensors, b0 + "ffn_down.weight", 64, kH, GgmlType::kQ8_0);
  // Block 1: DSA + MoE with MXFP4 stock experts.
  const std::string b1 = "blk.1.";
  Vec(&tensors, b1 + "attn_norm.weight", kH, GgmlType::kF32);
  Vec(&tensors, b1 + "hc_attn_read.weight", kS, GgmlType::kF32);
  Vec(&tensors, b1 + "hc_attn_write.weight", kS, GgmlType::kF32);
  Mat(&tensors, b1 + "hc_attn_mix.weight", kS, kS, GgmlType::kF32);
  Mat(&tensors, b1 + "attn_q.weight", kH, 32, GgmlType::kQ8_0);
  Mat(&tensors, b1 + "attn_k.weight", kH, 16, GgmlType::kQ8_0);
  Mat(&tensors, b1 + "attn_v.weight", kH, 16, GgmlType::kQ8_0);
  Mat(&tensors, b1 + "attn_output.weight", 32, kH, GgmlType::kQ8_0);
  Mat(&tensors, b1 + "indexer.attn_k.weight", kH, 8, GgmlType::kQ8_0);
  Mat(&tensors, b1 + "indexer.attn_q_b.weight", kH, 16, GgmlType::kQ8_0);
  Mat(&tensors, b1 + "indexer.proj.weight", kH, 2, GgmlType::kF32);
  Vec(&tensors, b1 + "indexer.q_norm.weight", kH, GgmlType::kF32);
  Vec(&tensors, b1 + "indexer.q_norm.bias", kH, GgmlType::kF32);
  Vec(&tensors, b1 + "indexer.k_norm.weight", 8, GgmlType::kF32);
  Vec(&tensors, b1 + "indexer.k_norm.bias", 8, GgmlType::kF32);
  Vec(&tensors, b1 + "hc_ffn_read.weight", kS, GgmlType::kF32);
  Vec(&tensors, b1 + "hc_ffn_write.weight", kS, GgmlType::kF32);
  Mat(&tensors, b1 + "hc_ffn_mix.weight", kS, kS, GgmlType::kF32);
  Vec(&tensors, b1 + "hc_moe_read.weight", kS, GgmlType::kF32);
  Vec(&tensors, b1 + "ffn_norm.weight", kH, GgmlType::kF32);
  Vec(&tensors, b1 + "ffn_pre_exp_norm.weight", kH, GgmlType::kF32);
  tensors.push_back(
      {b1 + "ffn_up_exps.weight", GgmlType::kMXFP4, {kL, kEf, kE}});
  tensors.push_back(
      {b1 + "ffn_down_exps.weight", GgmlType::kMXFP4, {kEf, kL, kE}});
  Mat(&tensors, b1 + "ffn_up_shexp.weight", kH, kEf, GgmlType::kQ8_0);
  Mat(&tensors, b1 + "ffn_down_shexp.weight", kEf, kH, GgmlType::kQ8_0);
  Mat(&tensors, b1 + "ffn_gate_inp.weight", kH, kE, GgmlType::kF32);
  Vec(&tensors, b1 + "exp_probs_b.bias", kE, GgmlType::kF32);
  Mat(&tensors, b1 + "ffn_latent_down.weight", kH, kL, GgmlType::kQ8_0);
  Mat(&tensors, b1 + "ffn_latent_up.weight", kL, kH, GgmlType::kQ8_0);
  Vec(&tensors, b1 + "ffn_routed_norm.weight", kL, GgmlType::kF32);

  const auto bytes = BuildGguf(fields, tensors);
  std::string error;
  const auto reader = superroc::core::GgufReader::OpenMemory(
      bytes.data(), bytes.size(), &error);
  Check(reader != nullptr, "open synthetic stock file: " + error);
  if (reader == nullptr) {
    std::cerr << g_failures << " failure(s)\n";
    return EXIT_FAILURE;
  }

  const auto config = ParseNemoChonkConfig(*reader, &error);
  Check(config.has_value(), "parse stock config: " + error);
  if (!config.has_value()) {
    std::cerr << g_failures << " failure(s)\n";
    return EXIT_FAILURE;
  }
  Check(config->nextn_predict_layers == 0, "missing nextn key means 0");
  Check(config->trunk_block_count == 2, "whole file is trunk");
  Check(!config->IsMtp(0) && !config->IsMtp(1), "no MTP block");
  Check(config->Layer(0)->mixer == NemoChonkMixerKind::kGdp, "block 0 GDP");
  Check(config->Layer(1)->mixer == NemoChonkMixerKind::kDsa, "block 1 DSA");
  Check(config->Layer(1)->ffn == NemoChonkFfnKind::kMoe, "block 1 MoE");

  const auto weights =
      superroc::models::nemochonk::Weights::Bind(*reader, *config, &error);
  Check(weights.has_value(), "bind stock mix: " + error);
  if (weights.has_value()) {
    Check(weights->bound_tensors == reader->GetTensorCount(),
          "every tensor bound once");
    const auto& moe = weights->layers[1].mlp;
    Check(moe.ffn_up_exps.type == GgmlType::kMXFP4, "up experts are MXFP4");
    Check(moe.ffn_down_exps.type == GgmlType::kMXFP4, "down experts are MXFP4");
  }

  // The same file with ROCmFP4 experts has no expert kernels: refused while
  // loading, with the formats that would run.
  for (TensorSpec& spec : tensors) {
    if (spec.type == GgmlType::kMXFP4) {
      spec.type = GgmlType::kQ4_0_ROCMFP4_FAST;
    }
  }
  const auto fp4_bytes = BuildGguf(fields, tensors);
  const auto fp4_reader = superroc::core::GgufReader::OpenMemory(
      fp4_bytes.data(), fp4_bytes.size(), &error);
  Check(fp4_reader != nullptr, "open the file with ROCmFP4 experts: " + error);
  if (fp4_reader != nullptr) {
    error.clear();
    const bool bound =
        superroc::models::nemochonk::Weights::Bind(*fp4_reader, *config, &error)
            .has_value();
    Check(!bound && error.find(superroc::models::nemochonk::kExpertTypesText) !=
                        std::string::npos,
          "ROCmFP4 experts are refused with the formats that run: " + error);
  }

  ExpertPathCases();

  if (g_failures != 0) {
    std::cerr << g_failures << " failure(s)\n";
    return EXIT_FAILURE;
  }
  std::cout << "stock_bind_test: ALL OK\n";
  return EXIT_SUCCESS;
}
