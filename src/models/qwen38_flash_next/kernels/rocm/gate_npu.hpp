// The gate of the linear-attention layers on the NPU while a prompt is read.
//
// One fused product gives both halves of such a layer: the q, k and v channels,
// which the GPU convolves and folds into the state, and the gate, which
// nothing needs before the state's output is written. The NPU computes the
// gate from the same rows while the GPU works on the other channels.
#pragma once

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/npu/npu_gemm.hpp"

namespace superroc::models::qwen38_flash_next::rocm {

class GateNpu {
public:
  // One layer's gate matrix on the device; `data` is null for a layer that has
  // none.
  struct Source {
    int type = 0;
    const void* data = nullptr;
  };

  // Null, with the reason in `why`, when the NPU stays off. The matrices have
  // `columns` outputs of `width` inputs; `what` names them in the log. A pass
  // of up to `max_rows` rows goes to the NPU, in pieces of its programs' rows.
  // `beside` lends its open NPU: products of other widths then take turns
  // there.
  static std::unique_ptr<GateNpu> Create(const std::vector<Source>& layers,
                                         std::uint32_t width,
                                         std::uint32_t columns,
                                         hipStream_t stream, std::string* why,
                                         const char* what = "the gate",
                                         std::uint32_t max_rows = 4096,
                                         const GateNpu* beside = nullptr);

  GateNpu(const GateNpu&) = delete;
  GateNpu& operator=(const GateNpu&) = delete;
  ~GateNpu();

  // Queues the runs for the F16 rows `x`, `pitch` values apart. False, with
  // nothing queued, when the GPU has to compute the gate itself. Runs that a
  // failed pass left behind are waited for first.
  bool Begin(std::size_t layer, const void* x, std::size_t pitch,
             std::uint32_t rows);

  // Queues the wait for them and writes the gate into the floats `out`,
  // `stride` values from row to row.
  bool Finish(float* out, std::size_t stride);
  // The same into F16 rows.
  bool FinishHalf(void* out, std::size_t stride);
  // The same into F16 rows through the squared, clamped activation.
  bool FinishSquaredRelu(void* out, std::size_t stride, float limit);

  // Once the queue is empty: whether everything since the last call is right.
  // After false the NPU is off, and the rows of that pass are not to be used.
  bool Settle(std::uint32_t rows, std::string* why);

private:
  GateNpu() = default;

  enum class As { kFloat, kHalf, kSquaredRelu };
  bool Land(void* out, std::size_t stride, As as, float limit = 0.0F);

  // Waits for the runs of a pass that stopped between Begin and Finish.
  void CloseAbandoned();
  // Returns every buffer to the NPU's owner. Only while no run uses them.
  void FreeBuffers();

  std::shared_ptr<::superroc::npu::NpuGemm> gemm_;
  hipStream_t stream_ = nullptr;
  std::string programs_;
  std::uint32_t width_ = 0;
  std::uint32_t slices_ = 0;
  std::vector<std::vector<int>> weights_;  // [layer][slice]
  // Two sets, because the next layer's rows are encoded before the GPU has
  // read the last gate of a queue that is ahead of it.
  struct Slot {
    int input = -1;
    std::uint8_t* input_device = nullptr;
    std::vector<int> results;
    std::vector<std::uint8_t*> results_device;
  };
  std::vector<Slot> slots_;  // one per piece of a wide pass
  std::uint64_t ticket_ = 0;
  std::uint32_t rows_ = 0;
  bool open_ = false;
  bool healthy_ = true;
  std::uint32_t pass_layers_ = 0;
  std::string what_;
  double pass_busy_ = 0;
  double pass_waited_ = 0;
};

}  // namespace superroc::models::qwen38_flash_next::rocm

#endif  // defined(ENGINE_ENABLE_HIP)
