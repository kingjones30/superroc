#ifndef SUPERROC_MODELS_QWEN_HIP_MTP_DETAIL_BATCH_SCRATCH_HPP_
#define SUPERROC_MODELS_QWEN_HIP_MTP_DETAIL_BATCH_SCRATCH_HPP_

#include <array>
#include <cstddef>
#include <cstdint>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace superroc::hip {

/// Buffers of a draft step that several sessions take together: their hidden
/// rows side by side, the LM head's rows for all of them, and the chosen
/// tokens. They hold nothing between steps, so one set serves every session
/// of a model.
struct QwenMtpBatchScratch {
  static constexpr std::size_t kMaxRows = 8;

  QwenMtpBatchScratch() = default;
  ~QwenMtpBatchScratch() { Release(); }
  QwenMtpBatchScratch(const QwenMtpBatchScratch&) = delete;
  QwenMtpBatchScratch& operator=(const QwenMtpBatchScratch&) = delete;
  QwenMtpBatchScratch(QwenMtpBatchScratch&&) = delete;
  QwenMtpBatchScratch& operator=(QwenMtpBatchScratch&&) = delete;

  /// Allocates on the first call; throws when the device refuses.
  void Ensure(std::size_t hidden_size, std::size_t logit_rows);
  /// The rows of a dense feed-forward that all sessions pass together. False
  /// when the device refuses: every session then runs its own.
  [[nodiscard]] bool EnsureFfn(std::size_t hidden_size,
                               std::size_t intermediate_size) noexcept;
  bool refused{false};            ///< the device refused once: do not ask again
  std::uint64_t shared_steps{0};  ///< draft steps taken by several sessions
  void Release() noexcept;

  float* hidden{nullptr};               // [kMaxRows][hidden]
  float* logits{nullptr};               // [kMaxRows][scored rows]
  float* ffn{nullptr};                  // [kMaxRows][hidden + 3 * intermediate]
  std::uint32_t* tokens{nullptr};       // [kMaxRows]
  float* probabilities{nullptr};        // [kMaxRows]
  std::uint32_t* host_tokens{nullptr};  // pinned, [kMaxRows]
  float* host_probabilities{nullptr};   // pinned, [kMaxRows]
  std::array<hipEvent_t, kMaxRows> ready{};  // a session's block is done
  std::size_t hidden_elems{0};
  std::size_t logit_elems{0};
  std::size_t ffn_elems{0};
};

/// Copies row[t][0, hidden) of `count` separate buffers to out[t].
void LaunchMtpGatherRows(const float* const* rows, std::size_t count,
                         std::size_t hidden, float* out, hipStream_t stream);

/// Per row of a shared head pass: the lowest index of the largest finite
/// logit, and its probability over the scored rows, in the arithmetic of the
/// one-session argmax and LaunchMtpTop1Probability. The scored rows are
/// head[t][0, head_rows) followed by tail[t][0, tail_rows).
void LaunchMtpDraftChoice(const float* head, const float* tail,
                          std::size_t count, std::size_t head_rows,
                          std::size_t tail_rows, std::uint32_t* tokens,
                          float* probabilities, hipStream_t stream);

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_QWEN_HIP_MTP_DETAIL_BATCH_SCRATCH_HPP_
