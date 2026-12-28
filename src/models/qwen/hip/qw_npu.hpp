#ifndef SUPERROC_MODELS_QWEN_HIP_QW_NPU_HPP_
#define SUPERROC_MODELS_QWEN_HIP_QW_NPU_HPP_

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/npu/npu_gemm.hpp"

namespace superroc::models {
struct QwenModelWeights;
}

namespace superroc::hip {

/// The NPU's part of a dense model's feed-forward block in the prompt pass.
///
/// The gate and up projections share their input, and only their product
/// (SwiGLU) is read afterwards. The NPU computes the last 1024-column slices of
/// both; the GPU computes the leading columns, waits inside its own queue, and
/// writes the NPU's columns through the same activation. Everything the NPU
/// reads or writes is staged by the GPU, so the host never touches a value.
///
/// Everything refuses to the GPU: Create returns null with a reason, Begin
/// returns false before it queues anything, and an NPU run that failed or timed
/// out fails the prompt it belongs to and keeps the NPU off from then on.
class QwNpu {
public:
  ~QwNpu();
  QwNpu(const QwNpu&) = delete;
  QwNpu& operator=(const QwNpu&) = delete;

  /// `halves` is the number of prompt pieces that can be open at once (1 or 2).
  /// `*why` is "off" when nobody asked for the NPU.
  static std::unique_ptr<QwNpu> Create(const models::QwenModelWeights& weights,
                                       std::uint32_t max_batch, int halves,
                                       hipStream_t stream, std::string* why);

  /// Queues one layer of piece `half`: the GPU encodes the `rows` F16 input
  /// rows, then the NPU runs. Returns how many of the last gate and up columns
  /// it computes; 0 = this block stays on the GPU. `paired` = another piece
  /// keeps the GPU busy until Finish, so the NPU takes all that it has.
  std::uint32_t Begin(int half, bool paired, std::uint32_t layer, const void* x,
                      std::uint32_t rows);

  /// Queues the wait for what Begin started and the landing of the NPU's
  /// columns in the F16 rows of `act`, `ldy` values apart.
  bool Finish(int half, void* act, std::uint32_t ldy);

  void ResetPass();
  /// Waits for the queue and reads the outcome of the runs since ResetPass.
  /// False = one of them failed; their prompt must fail too. After the first
  /// long pairs it also moves columns between the NPU and the GPU, so that
  /// neither waits for the other.
  bool EndPass(std::size_t rows);

  /// Bytes of the weight buffers this NPU holds (the gate and up slices of
  /// every layer, in the NPU's own encoding).
  [[nodiscard]] std::size_t WeightCopyBytes() const noexcept;

private:
  struct Half {
    int a = -1;          // input rows
    std::vector<int> c;  // gate slices, then up slices
    std::uint8_t* a_device = nullptr;
    std::vector<std::uint8_t*> c_device;
    std::uint64_t ticket = 0;
    std::uint32_t rows = 0;
    std::uint32_t first = 0;  // first slice of this run
    bool open = false;
  };

  QwNpu() = default;

  /// Once the split stands: gives back what only a larger share would need.
  void DropSpareSlices();

  std::unique_ptr<::superroc::npu::NpuGemm> gemm_;
  hipStream_t stream_ = nullptr;
  std::string programs_;
  std::uint32_t k_ = 0;
  std::uint32_t columns_ = 0;
  std::uint32_t slices_ = 0;      // slices whose weights the NPU has
  std::uint32_t paired_ = 0;      // of them, taken for a piece with a partner
  std::uint32_t alone_ = 0;       // and for one without
  int to_measure_ = 0;            // long pairs that still move the split
  std::uint64_t last_ticket_{0};  // of this pass, for Settled
  // Per layer: the gate slices, then the up slices.
  std::vector<std::vector<int>> b_;
  std::array<Half, 2> halves_;
  bool healthy_ = true;
  bool queued_ = false;
  std::uint32_t pass_layers_ = 0;
  std::uint32_t pass_runs_ = 0;
  bool pass_paired_ = false;
  std::chrono::steady_clock::time_point pass_start_;
  double pass_busy_ = 0;    // the NPU's clock at the start of the pass
  double pass_waited_ = 0;  // the same for the GPU's waits
};

/// Rows that a prompt pass should hold while the NPU takes part, else 0.
std::uint32_t QwenNpuPromptRows();

/// What the NPU's copy of the weights can take at most: the gate and up
/// columns of every layer in the NPU's own encoding. The split decides the
/// share it really takes, which an executor's GetMemoryUsage reports once it
/// exists; the claim that is made before then takes this ceiling. 0 when this
/// model cannot take the NPU, or nobody asked for one.
[[nodiscard]] std::size_t QwenNpuWeightCopyCeilingBytes(
    const models::QwenModelWeights& weights, std::uint32_t max_batch);

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_QWEN_HIP_QW_NPU_HPP_
