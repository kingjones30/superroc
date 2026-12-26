#pragma once
#include "src/core/hip/hip_utils.hpp"
#include "src/models/qwen/forward.hpp"

namespace superroc::hip {
// Per prompt executor. Shared model weights stay immutable. A CPU block
// updates its own KV and recurrence exactly once per position.
class CpuPrefix {
public:
  // Full attention appears exactly where (index + 1) % interval == 0.
  // A prefix of N blocks has floor(N / interval) such layers.
  CpuPrefix(const core::ModelConfig& c, unsigned count, unsigned context)
      : count_(count),
        context_(context),
        kv_(count / c.full_attention_interval, c.num_key_value_heads, context,
            c.head_dim),
        ssm_(count, c.SsmQkvSize(), c.ssm_conv_kernel, c.ssm_time_step_rank,
             c.ssm_state_size, c.SsmValueSize()),
        scratch_(c) {}
  void Reset() {
    kv_.Reset();
    ssm_.Reset();
    interrupted_ = false;
  }
  unsigned Run(const models::QwenModelWeights& w, unsigned pos, unsigned rows,
               float* device, hipStream_t stream) {
    if (interrupted_)
      throw std::runtime_error("CPU prefix interrupted. Reset before retry");
    if (pos != kv_.GetCurrentPos() || pos > context_ || rows > context_ - pos)
      throw std::runtime_error("CPU prefix requires sequential text positions");
    const auto width = w.config.hidden_size;
    hidden_.resize(static_cast<std::size_t>(rows) * width);
    auto bytes = hidden_.size() * sizeof(float);
    HIP_CHECK(hipMemcpyAsync(hidden_.data(), device, bytes,
                             hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    // A failed transfer after updating recurrent state cannot be replayed.
    // Poison this executor until Reset rather than double-applying a row.
    interrupted_ = true;
    for (unsigned row = 0; row < rows; ++row) {
      auto hidden = std::span<float>(hidden_).subspan(row * width, width);
      for (unsigned l = 0; l < count_; ++l)
        models::ForwardLayer(hidden, w.layers[l], w.config, kv_, ssm_, l,
                             pos + row, scratch_);
      kv_.AdvancePos();
    }
    HIP_CHECK(hipMemcpyAsync(device, hidden_.data(), bytes,
                             hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    interrupted_ = false;
    return count_;
  }

private:
  unsigned count_, context_;
  bool interrupted_ = false;
  models::QwenKvCache kv_;
  models::QwenSsmCache ssm_;
  models::QwenScratchArena scratch_;
  std::vector<float> hidden_;
};
}  // namespace superroc::hip
