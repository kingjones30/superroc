// IQ4_XS expert binding: gate/up IQ4_XS + down Q4_K bind, IQ2_XXS refused.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen38_flash_next/weights.hpp"

namespace qfn = superroc::models::qwen38_flash_next;
namespace core = superroc::core;

namespace {

using Metadata = std::map<
    std::string,
    std::variant<std::uint32_t, float, std::string, std::vector<std::uint64_t>,
                 std::vector<std::int64_t>, std::vector<double>>>;

void Require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

struct TensorSpec {
  std::string name;
  core::GgmlType type;
  std::uint64_t cols;
  std::uint64_t rows;
  std::uint64_t experts{1};
};

std::size_t EncodedRowBytes(const TensorSpec& spec) {
  // The binder has no size for a format it refuses; the file still needs one.
  if (spec.type == core::GgmlType::kIQ2_XXS) {
    return static_cast<std::size_t>(spec.cols) / 256 * 66;
  }
  qfn::TensorRef ref;
  ref.type = spec.type;
  ref.cols = spec.cols;
  ref.rows = spec.rows;
  return ref.RowBytes();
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
          } else {
            pod(std::uint32_t{9});
            using E = typename T::value_type;
            pod(std::uint32_t{std::is_same_v<E, std::uint64_t>  ? 10U
                              : std::is_same_v<E, std::int64_t> ? 11U
                                                                : 12U});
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
    if (spec.experts == 1) {
      pod(std::uint32_t{2});
      pod(spec.cols);
      pod(spec.rows);
    } else {
      pod(std::uint32_t{3});
      pod(spec.cols);
      pod(spec.rows);
      pod(spec.experts);
    }
    pod(static_cast<std::uint32_t>(spec.type));
    pod(offset);
    const std::size_t size = EncodedRowBytes(spec) * spec.rows * spec.experts;
    offset = (offset + size + 31) / 32 * 32;
  }
  bytes.resize((bytes.size() + 31) / 32 * 32);
  bytes.resize(bytes.size() + offset);
  return bytes;
}

std::string BindError(const Metadata& fields,
                      const std::vector<TensorSpec>& tensors) {
  auto bytes = BuildGguf(fields, tensors);
  std::string open_error;
  const auto reader =
      core::GgufReader::OpenMemory(bytes.data(), bytes.size(), &open_error);
  Require(reader != nullptr, "GGUF image rejected: " + open_error);
  std::string bind_error;
  const auto weights = qfn::ModelWeights::Bind(*reader, &bind_error);
  Require(!weights.has_value(), "a trunk without all layers bound");
  return bind_error;
}

Metadata Qwen4Metadata() {
  Metadata fields{{"general.architecture", std::string{"qwen4exp"}}};
  for (const auto& [key, value] :
       std::initializer_list<std::pair<const char*, std::uint32_t>>{
           {"block_count", 40},
           {"embedding_length", 2048},
           {"context_length", 128},
           {"hyper_connection.count", 4},
           {"hyper_connection.low_rank", 256},
           {"full_attention_interval", 4},
           {"attention.head_count", 16},
           {"attention.head_count_kv", 2},
           {"attention.key_length", 256},
           {"rope.dimension_count", 64},
           {"attention.indexer.head_count", 4},
           {"attention.indexer.key_length", 128},
           {"attention.indexer.top_k", 2048},
           {"ssm.conv_kernel", 4},
           {"ssm.state_size", 128},
           {"ssm.group_count", 16},
           {"ssm.time_step_rank", 32},
           {"ssm.inner_size", 4096},
           {"expert_count", 256},
           {"expert_used_count", 8},
           {"expert_feed_forward_length", 512},
           {"expert_shared_feed_forward_length", 512}}) {
    fields[std::string{"qwen4exp."} + key] = value;
  }
  fields["qwen4exp.attention.layer_norm_rms_epsilon"] = 1e-6F;
  fields["qwen4exp.rope.freq_base"] = 1e7F;
  fields["qwen4exp.rope.dimension_sections"] =
      std::vector<std::uint64_t>{11, 11, 10, 0};
  std::vector<std::uint64_t> ratios(40);
  for (std::size_t i = 3; i < ratios.size(); i += 4) {
    ratios[i] = 4;
  }
  fields["qwen4exp.attention.compress_ratios"] = ratios;
  return fields;
}

void CheckRowGeometry() {
  qfn::TensorRef gate;
  gate.type = core::GgmlType::kIQ4_XS;
  gate.cols = 2048;
  gate.rows = 512;
  Require(gate.RowBytes() == 1088, "IQ4_XS gate row is not 1088 bytes");
  qfn::TensorRef up = gate;
  Require(up.RowBytes() == 1088, "IQ4_XS up row is not 1088 bytes");
  qfn::TensorRef down;
  down.type = core::GgmlType::kQ4_K;
  down.cols = 512;
  down.rows = 2048;
  Require(down.RowBytes() == 288, "Q4_K down row is not 288 bytes");
  qfn::TensorRef bad;
  bad.type = core::GgmlType::kIQ2_XXS;
  bad.cols = 2048;
  bad.rows = 512;
  Require(bad.RowBytes() == 0, "IQ2_XXS row must be 0");
}

std::vector<TensorSpec> PrefixTensors() {
  const auto f32 = core::GgmlType::kF32;
  const auto q8 = core::GgmlType::kQ8_0;
  std::vector<TensorSpec> t;
  t.push_back({"token_embd.weight", q8, 2048, 64});
  t.push_back({"output.weight", q8, 2048, 64});
  t.push_back({"output_hc_norm.weight", f32, 8192, 1});
  t.push_back({"output_hc_down.weight", q8, 8192, 256});
  t.push_back({"output_hc_up.weight", q8, 256, 8192});
  const std::string p = "blk.0.";
  t.push_back({p + "hc_attn_norm.weight", f32, 8192, 1});
  t.push_back({p + "hc_attn_down.weight", q8, 8192, 256});
  t.push_back({p + "hc_attn_inject.weight", f32, 8192, 4});
  t.push_back({p + "hc_attn_up.weight", core::GgmlType::kQ6_K, 256, 8192});
  t.push_back({p + "hc_ffn_norm.weight", f32, 8192, 1});
  t.push_back({p + "hc_ffn_down.weight", q8, 8192, 256});
  t.push_back({p + "hc_ffn_inject.weight", f32, 8192, 4});
  t.push_back({p + "hc_ffn_up.weight", core::GgmlType::kQ6_K, 256, 8192});
  t.push_back({p + "attn_qkv.weight", q8, 2048, 8192});
  t.push_back({p + "attn_gate.weight", q8, 2048, 4096});
  t.push_back({p + "ssm_conv1d.weight", f32, 4, 8192});
  t.push_back({p + "ssm_beta.weight", f32, 2048, 32});
  t.push_back({p + "ssm_alpha.weight", f32, 2048, 32});
  t.push_back({p + "ssm_dt.bias", f32, 32, 1});
  t.push_back({p + "ssm_a", f32, 32, 1});
  t.push_back({p + "ssm_norm.weight", f32, 128, 1});
  t.push_back({p + "ssm_out.weight", q8, 4096, 2048});
  t.push_back({p + "ffn_gate_inp.weight", f32, 2048, 256});
  return t;
}

void CheckExpertBinds() {
  const auto fields = Qwen4Metadata();
  auto good = PrefixTensors();
  good.push_back(
      {"blk.0.ffn_gate_exps.weight", core::GgmlType::kIQ4_XS, 2048, 512, 256});
  good.push_back(
      {"blk.0.ffn_up_exps.weight", core::GgmlType::kIQ4_XS, 2048, 512, 256});
  good.push_back(
      {"blk.0.ffn_down_exps.weight", core::GgmlType::kQ4_K, 512, 2048, 256});
  const std::string err = BindError(fields, good);
  // The file ends after the experts, so the first tensor the binder misses
  // must be the one it reads next: everything before it was accepted.
  Require(err.find("missing tensor blk.0.ffn_gate_inp_shexp.weight") !=
              std::string::npos,
          "IQ4_XS gate/up + Q4_K down did not bind: " + err);
}

void CheckIq2XxsRefused() {
  const auto fields = Qwen4Metadata();
  auto bad = PrefixTensors();
  bad.push_back(
      {"blk.0.ffn_gate_exps.weight", core::GgmlType::kIQ2_XXS, 2048, 512, 256});
  const std::string err = BindError(fields, bad);
  Require(err.find("blk.0.ffn_gate_exps.weight") != std::string::npos,
          "IQ2_XXS refusal misses the tensor name: " + err);
  Require(err.find("IQ2_XXS") != std::string::npos,
          "IQ2_XXS refusal misses the type: " + err);
}

}  // namespace

int main() {
  CheckRowGeometry();
  CheckExpertBinds();
  CheckIq2XxsRefused();
  std::cout << "IQ4_XS expert binding checks passed.\n";
  return 0;
}
