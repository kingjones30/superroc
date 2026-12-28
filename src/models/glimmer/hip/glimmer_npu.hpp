#pragma once

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/npu/level_ffn.hpp"
#include "src/npu/npu_gemm.hpp"

namespace superroc::models {
struct QwenModelWeights;
}

namespace superroc::hip {

/// The feed-forward block of Glimmer's prompt pass on both units: the NPU
/// computes the first hidden channels from the block's input to their part of
/// its output, the GPU the others at the same time, and adds the two parts.
///
/// Create returns null with a reason, and FeedForward false before it queues
/// anything, when the block stays on the GPU. An NPU run that failed or timed
/// out fails the prompt it belongs to and keeps the NPU off from then on.
class GlimmerNpu {
public:
  ~GlimmerNpu();
  GlimmerNpu(const GlimmerNpu&) = delete;
  GlimmerNpu& operator=(const GlimmerNpu&) = delete;

  /// `*why` is "off" when nobody asked for the NPU. `weights` must outlive the
  /// object.
  static std::unique_ptr<GlimmerNpu> Create(
      const models::QwenModelWeights& weights, std::uint32_t max_batch,
      hipStream_t stream, std::string* why);

  /// Queues the block of one layer: `rows` normed F16 rows in, floats out.
  /// `gate` (floats) and `act` (halves) are room for the GPU's channels.
  bool FeedForward(std::size_t layer, const void* input, float* gate, void* act,
                   float* out, std::size_t rows);

  /// Begin plus Finish of half 0, split so that two prompt halves can take
  /// turns: Begin queues the input encoding, the NPU runs and the GPU's part
  /// of gate, up and down into `out`; Finish queues the wait and adds the
  /// NPU's part to `out`. `paired` says another half keeps the GPU busy
  /// until Finish. False from Begin queues nothing the caller must finish.
  bool Begin(int half, bool paired, std::size_t layer, const void* input,
             float* gate, void* act, float* out, std::size_t rows);
  bool Finish(int half, float* out, std::size_t rows);

  /// Whether a second half has buffers of its own.
  [[nodiscard]] bool Paired() const noexcept { return slots_[1].input >= 0; }

  void ResetPass();
  /// Waits for the queue and reads the outcome of the runs since ResetPass.
  /// False = one of them failed; their prompt must fail too. The first long
  /// passes also move channels to the GPU until it does not wait any more.
  bool EndPass(std::size_t rows);

  /// Bytes of the weight buffers this NPU holds (the feed-forward channels of
  /// every layer, in the NPU's own rows).
  [[nodiscard]] std::size_t WeightCopyBytes() const noexcept;

private:
  explicit GlimmerNpu(const models::QwenModelWeights& weights)
      : weights_(weights) {}

  const models::QwenModelWeights& weights_;
  std::unique_ptr<::superroc::npu::NpuGemm> gemm_;
  hipStream_t stream_ = nullptr;
  ::superroc::npu::LevelFfn ffn_;  // the channels whose weights the NPU has
  std::size_t used_ = 0;           // of them, taken now
  std::size_t max_rows_ = 0;
  // The NPU's buffers of one prompt half. A run that was submitted and
  // nothing waits for yet is open; ResetPass waits for it, because it still
  // reads the input and the hidden buffers.
  struct Slot {
    int input = -1;
    int hidden = -1;
    int result = -1;
    std::uint64_t ticket = 0;
    bool open = false;
    bool gpu_ok = false;  // the GPU's part of the open block queued cleanly
  };
  std::array<Slot, 2> slots_;
  std::vector<int> packed_;       // per layer
  int to_measure_ = 0;            // long passes that still move the split
  std::uint64_t last_ticket_{0};  // of this pass, for Settled
  bool healthy_ = true;
  bool pass_paired_ = false;  // a Begin of this pass had a partner
  std::uint32_t pass_layers_ = 0;
  std::chrono::steady_clock::time_point pass_start_;
  double pass_busy_ = 0;    // the NPU's clock at the start of the pass
  double pass_waited_ = 0;  // the same for the GPU's waits
};

/// What the NPU's copy of the weights can take at most: the feed-forward
/// channels of every layer in the NPU's own rows. The split decides the share
/// it really takes, which an executor's GetMemoryUsage reports once it exists;
/// the claim that is made before then takes this ceiling. 0 when this model
/// cannot take the NPU, or nobody asked for one.
[[nodiscard]] std::size_t GlimmerNpuWeightCopyCeilingBytes(
    const models::QwenModelWeights& weights);

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
