// gemma4_npu.hpp — the NPU's share of Gemma 4's dense feed-forward
// in a prompt pass: the first channels of gate and up.
//
// The NPU computes plain runs (no join) from the block's input, the GPU
// the other channels at the same time. The activation over all channels
// and the whole down projection stay on the GPU. A share of down is a
// second step, not built here.
#pragma once

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/models/gemma4/config.hpp"

namespace superroc::npu {
class NpuGemm;
}  // namespace superroc::npu

namespace superroc::models::gemma4::gpu {

// One layer's gate and up weights on the device.
struct Gemma4NpuLayer {
  const void* gate{nullptr};
  const void* up{nullptr};
  core::GgmlType gate_type{core::GgmlType::kF32};
  core::GgmlType up_type{core::GgmlType::kF32};
};

// GELU (tanh form) over rows of gate/up, for the NPU path. Same bits as
// the dense prefill's split kernel; today's path is untouched.
bool Gemma4GeluRows(const float* gate, const float* up, float* h, std::size_t n,
                    hipStream_t stream);

class Gemma4Npu {
public:
  ~Gemma4Npu();
  Gemma4Npu(const Gemma4Npu&) = delete;
  Gemma4Npu& operator=(const Gemma4Npu&) = delete;

  // `*why` is "off" when nobody asked for the NPU.
  static std::unique_ptr<Gemma4Npu> Create(
      const Config& config, const std::vector<Gemma4NpuLayer>& layers,
      std::uint32_t max_batch, hipStream_t stream, std::string* why);

  // Queues one layer's gate/up: NPU's first channels plus the GPU's
  // rest, into `gate_out`/`up_out` ([rows][hidden_ff] floats).
  // False before anything is queued; true owns the rest.
  bool GateUp(std::size_t layer, const float* input, float* gate_out,
              float* up_out, std::size_t rows);

  void SetStream(hipStream_t stream) { stream_ = stream; }
  std::size_t Channels() const { return used_; }
  std::size_t Hidden() const { return hidden_ff_; }
  std::size_t Width() const { return width_; }

  void ResetPass();
  // False = a run failed; the prompt must fail too.
  bool EndPass(std::size_t rows);

private:
  Gemma4Npu() = default;

  Config config_{};
  std::vector<Gemma4NpuLayer> layers_;
  std::unique_ptr<::superroc::npu::NpuGemm> gemm_;
  hipStream_t stream_{nullptr};
  std::size_t width_{0};
  std::size_t hidden_ff_{0};
  std::size_t used_{0};
  std::size_t max_rows_{0};
  int tiles_{-1};
  int result_gate_{-1};
  int result_up_{-1};
  __half* input_f16_{nullptr};
  float* gpu_gate_{nullptr};
  float* gpu_up_{nullptr};
  std::vector<int> packed_;
  bool healthy_{true};
  bool open_{false};
  std::uint64_t open_ticket_{0};
  std::uint32_t pass_layers_{0};
};

}  // namespace superroc::models::gemma4::gpu
#endif  // defined(ENGINE_ENABLE_HIP)
