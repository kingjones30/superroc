// The name of a mixture-of-experts model's prompt route, which a saved
// conversation carries: a state left by the F16 route must not be continued by
// the grouped one, nor the other way round. The switches are read once per
// process, so each setting is a run of its own:
//   moe_prompt_route_test off | experts | mixers | both
#include <cstdlib>
#include <iostream>
#include <string>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/state.hpp"

namespace {

using superroc::core::GgmlType;
using superroc::hip::MoeF16PromptRoute;
using superroc::models::QwenModelWeights;

constexpr GgmlType kPacked = GgmlType::kQ4_0_ROCMFP4_FAST;

int failures = 0;

void Check(const std::string& got, const std::string& want, const char* what) {
  if (got == want)
    return;
  ++failures;
  std::cerr << "FAIL " << what << ": \"" << got << "\", want \"" << want
            << "\"\n";
}

/// Three linear-attention layers and one full-attention layer, all with
/// experts, every tensor of the two routes in `experts` or `mixers`.
QwenModelWeights Weights(GgmlType experts, GgmlType mixers) {
  QwenModelWeights weights;
  weights.config.hidden_size = 2048;
  weights.config.head_dim = 256;
  weights.config.num_attention_heads = 16;
  weights.config.ssm_inner_size = 4096;
  weights.config.is_moe = true;
  weights.layers.resize(4);
  for (std::size_t i = 0; i < weights.layers.size(); ++i) {
    auto& layer = weights.layers[i];
    layer.is_moe = true;
    layer.is_full_attention = i == 3;
    layer.ffn_gate_exps.type = experts;
    layer.ffn_up_exps.type = experts;
    layer.ffn_down_exps.type = experts;
    for (auto* tensor : {&layer.attn_q, &layer.attn_k, &layer.attn_v,
                         &layer.attn_output, &layer.attn_qkv, &layer.attn_gate,
                         &layer.ssm_alpha, &layer.ssm_beta, &layer.ssm_out}) {
      tensor->type = mixers;
    }
  }
  return weights;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "off";
  const bool experts = mode == "experts" || mode == "both";
  const bool mixers = mode == "mixers" || mode == "both";
  for (const char* name :
       {"SUPERROC_MOE_F16_EXPERTS", "SUPERROC_MOE_F16_MIXERS",
        "SUPERROC_QWEN_FP4_F16_PREFILL", "SUPERROC_CANONICAL_CACHE"}) {
    unsetenv(name);
  }
  if (experts)
    setenv("SUPERROC_MOE_F16_EXPERTS", "1", 1);
  if (mixers)
    setenv("SUPERROC_MOE_F16_MIXERS", "1", 1);

  Check(MoeF16PromptRoute(Weights(kPacked, kPacked)),
        experts && mixers ? "f16-experts-mixers-v1"
        : experts         ? "f16-experts-v1"
        : mixers          ? "f16-mixers-v1"
                          : "",
        "a file with packed experts and mixers");
  Check(MoeF16PromptRoute(Weights(kPacked, GgmlType::kQ6_K)),
        experts ? "f16-experts-v1" : "", "a file with stock mixers");
  Check(MoeF16PromptRoute(Weights(GgmlType::kQ6_K, kPacked)),
        mixers ? "f16-mixers-v1" : "", "a file with stock experts");

  QwenModelWeights dense = Weights(kPacked, kPacked);
  for (auto& layer : dense.layers)
    layer.is_moe = false;
  Check(MoeF16PromptRoute(dense), "", "a file without experts");
  QwenModelWeights flint = Weights(kPacked, kPacked);
  flint.config.flint = true;
  Check(MoeF16PromptRoute(flint), "", "a family with its own prompt pass");
  std::cout << (failures == 0 ? "PASS" : "FAIL") << " moe_prompt_route " << mode
            << '\n';
  return failures == 0 ? 0 : 1;
}
