#pragma once

#include <cstddef>
#include <cstdlib>
#include <initializer_list>
#include <stdexcept>
#include <string_view>

#include "src/core/gguf_reader.hpp"

namespace superroc::hip::lfm2_npu {

// The same switch controls allocation and the normative half-row path.
inline bool HalfDenseEnabled() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_LFM2_PF_F16DENSE");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}

template<class Weights>
bool Eligible(const Weights& weights, const char* mode, bool canonical,
              std::size_t cpu_layers, std::size_t batch) {
  if (!mode || std::string_view(mode) != "on" || canonical || cpu_layers ||
      batch < 1024 || !HalfDenseEnabled())
    return false;
  const auto& c = weights.config;
  if (!c.lfm2 || c.llama || c.attention_only || c.inkling2 || c.flint ||
      c.is_moe || c.expert_count || c.expert_used_count || c.moe_sigmoid_bias ||
      !c.num_layers || c.dense_lead_layers != c.num_layers ||
      weights.layers.size() != c.num_layers || c.hidden_size < 1024 ||
      c.hidden_size % 512 || c.intermediate_size < 2048 ||
      c.intermediate_size % 32)
    return false;
  const std::size_t elements = std::size_t{c.hidden_size} * c.intermediate_size;
  for (const auto& layer : weights.layers) {
    if (layer.is_moe || !layer.ffn_gate_inp.empty() ||
        !layer.ffn_gate_exps.empty() || !layer.ffn_up_exps.empty() ||
        !layer.ffn_down_exps.empty())
      return false;
    for (const auto* w : {&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down}) {
      if (w->empty() || w->type != core::GgmlType::kQ4_0_ROCMFP4_FAST ||
          w->num_elements != elements || !w->FitsAvailableStorage())
        return false;
    }
  }
  return true;
}

// The shared pass guard drains and retires the helper on failure. Translate
// its Llama-specific diagnostic before the LFM2 checkpoint can be published.
template<class Pass>
void Finish(Pass& pass) {
  try {
    pass.Finish();
  } catch (const std::runtime_error&) {
    throw std::runtime_error("LFM2 NPU prefill failed; discarding prompt");
  }
}

}  // namespace superroc::hip::lfm2_npu
