#pragma once

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string_view>

#include "src/core/gguf_reader.hpp"

namespace superroc::hip::llama_npu {

// Explicit opt-in for the preview. The level packer takes a single type for
// all three matrices. Mixed or truncated files must stay on the GPU.
template<class Weights>
bool Eligible(const Weights& weights, const char* mode, bool canonical,
              std::size_t cpu_layers, std::size_t batch) {
  if (!mode || std::string_view(mode) != "on" || canonical || cpu_layers ||
      batch < 1024)
    return false;
  const auto& c = weights.config;
  if (!c.llama || c.attention_only || c.is_moe || c.expert_count || c.lfm2 ||
      c.inkling2 || c.flint || !c.num_layers ||
      weights.layers.size() != c.num_layers || c.hidden_size < 1024 ||
      c.hidden_size % 512 || c.intermediate_size < 2048 ||
      c.intermediate_size % 32)
    return false;
  const std::size_t elements = std::size_t{c.hidden_size} * c.intermediate_size;
  for (const auto& layer : weights.layers) {
    for (const auto* w : {&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down}) {
      if (w->empty() || w->type != core::GgmlType::kQ4_0_ROCMFP4_FAST ||
          w->num_elements != elements || !w->FitsAvailableStorage())
        return false;
    }
  }
  // GlimmerNpu::Create checks the chosen split, stream descriptors, image,
  // device, memory reserve and packing before accepting any work.
  return true;
}

// Do not commit the KV watermark or expose logits before checking EndPass.
// On cancellation or failed work drain outstanding tickets and retire the
// helper before the next prompt. Its destructor synchronizes the stream.
template<class Npu>
class Pass {
public:
  Pass(std::unique_ptr<Npu>& owner, std::size_t rows)
      : owner_(owner), rows_(rows), active_(rows >= 1024 && owner != nullptr) {
    if (active_)
      owner_->ResetPass();
  }
  Pass(const Pass&) = delete;
  Pass& operator=(const Pass&) = delete;
  ~Pass() {
    if (active_) {
      owner_->ResetPass();
      owner_.reset();
    }
  }
  Npu* Get() const { return active_ ? owner_.get() : nullptr; }
  void Finish() {
    if (active_ && !owner_->EndPass(rows_))
      throw std::runtime_error("Llama NPU prefill failed; discarding prompt");
    active_ = false;
  }

private:
  std::unique_ptr<Npu>& owner_;
  std::size_t rows_;
  bool active_;
};

}  // namespace superroc::hip::llama_npu
