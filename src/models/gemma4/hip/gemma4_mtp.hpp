// gemma4_mtp.hpp — the gemma4 drafter (`gemma4-assistant`) on the GPU.
//
// One draft step at query position p (mtp.hpp has the graph): the target's
// token embedding of the fed token, scaled, concatenated with the fed hidden
// row; pre_projection; 4 blocks whose attention reads the TARGET's stored
// keys and values (sliding blocks: the target's last sliding ring, keys
// p - 1023 .. p - 1; full block: the target's last full V-hat plane, keys
// 0 .. p - 1); the tied head; post_projection into the next step's hidden
// row. Every step of a chain uses the same p; the drafter writes no state.
//
// Kernels: the tree's shared Q8_0 GEMV, RMS norm, embedding lookup and argmax
// operators, the gemma4 attention decode kernels (called with position
// p - 1, and for the ring a window one shorter, which is exactly the
// drafter's mask), the gemma4 dense GELU feed-forward, and one kernel of this
// file (the query's per-head RMS norm and RoPE).
//
// A head shortlist (SetShortlist) scores only the listed vocabulary rows
// (a permuted copy of the head) and maps the winner back to its token id. A
// proposal only changes how many drafted tokens the target accepts, never
// the verified output: the target checks every drafted token.

#ifndef SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_MTP_HPP_
#define SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_MTP_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/gemma4/hip/gemma4_kernels.hpp"
#include "src/models/gemma4/mtp.hpp"

namespace superroc::models::gemma4::gpu {

/// What the drafter reads of the target (device pointers, owned by the
/// target engine). `swa.window` is the target's sliding window (1024): the
/// drafter's mask takes the shorter of it and its own window.
struct MtpTargetView {
  Gemma4RingView swa;                 ///< the target's last sliding block
  Gemma4FullPlaneView full;           ///< the target's last full block
  const float* full_k_norm{nullptr};  ///< that block's k_norm [512]
  const void* embd{nullptr};          ///< the target's token_embd
  core::GgmlType embd_type{core::GgmlType::kQ8_0};
  std::uint32_t target_hidden{0};  ///< 2816
};

/// Per-head RMS norm with weight, then NEOX RoPE at `pos` (running-product
/// angle, `factors` per pair or null) of q [heads][head_dim] in place. The
/// arithmetic of the target's q norm + RoPE kernel. head_dim 256 or 512.
Gemma4Status Gemma4MtpQNormRope(float* q, const float* q_norm,
                                const float* factors, float eps, float base,
                                std::uint32_t head_dim, std::uint32_t heads,
                                std::uint32_t pos, hipStream_t stream);

/// out[i] = map[index[i]] for n entries (shortlist index -> token id); an
/// index at or past map_size gives 0.
Gemma4Status Gemma4MtpMapIds(const std::uint32_t* index,
                             const std::int32_t* map, std::uint32_t map_size,
                             std::uint32_t n, std::uint32_t* out,
                             hipStream_t stream);

/// Every stage row of the last step, for a stage-by-stage comparison against
/// a CPU reference. Device pointers, valid until the next step; the block
/// stages are kept per block (`blocks` rows of each), the rest are the final
/// row. `q_stride` is heads * key_length (the widest query row), so a
/// sliding block's rows of heads * key_length_swa floats start at the same
/// block offset.
struct MtpStageRows {
  const float* embedding{nullptr};       ///< [2 * target_hidden]
  const float* pre{nullptr};             ///< [hidden]
  const float* block_x_in{nullptr};      ///< [blocks][hidden]
  const float* block_n{nullptr};         ///< [blocks][hidden]
  const float* block_q{nullptr};         ///< [blocks][q_stride]
  const float* block_att{nullptr};       ///< [blocks][q_stride]
  const float* block_o{nullptr};         ///< [blocks][hidden]
  const float* block_o_norm{nullptr};    ///< [blocks][hidden]
  const float* block_attn_out{nullptr};  ///< [blocks][hidden]
  const float* block_m{nullptr};         ///< [blocks][hidden]
  const float* block_ffn{nullptr};       ///< [blocks][hidden]
  const float* block_x_out{nullptr};     ///< [blocks][hidden]
  const float* final_n{nullptr};         ///< [hidden]
  const float* logits{nullptr};          ///< [LogitCount()]
  const float* h_out{nullptr};           ///< [target_hidden]
  std::uint32_t blocks{0};
  std::uint32_t hidden{0};
  std::uint32_t q_stride{0};
};

class MtpGpu {
public:
  ~MtpGpu();
  MtpGpu(const MtpGpu&) = delete;
  MtpGpu& operator=(const MtpGpu&) = delete;

  /// Opens and binds the drafter GGUF and uploads its weights. `max_context`
  /// sizes the attention scratch.
  [[nodiscard]] static std::unique_ptr<MtpGpu> Load(
      const std::string& path, std::uint32_t max_context,
      std::string* error_msg = nullptr);

  [[nodiscard]] const MtpConfig& config() const noexcept;
  [[nodiscard]] std::size_t WeightBytes() const noexcept;

  /// Scores only the head rows of `ids` (distinct token ids); an empty list
  /// restores the full head.
  [[nodiscard]] bool SetShortlist(const std::vector<std::int32_t>& ids,
                                  std::string* error_msg = nullptr);

  /// A chain of `depth` draft steps at query position `pos` (>= 1): the first
  /// step is fed `token` and `h_in` (device, target hidden floats); writes
  /// the proposals to `out` (host, depth ids). Synchronizes `stream` once.
  [[nodiscard]] bool Draft(const MtpTargetView& target, std::int32_t token,
                           const float* h_in, std::uint32_t pos,
                           std::uint32_t depth, std::int32_t* out,
                           hipStream_t stream,
                           std::string* error_msg = nullptr);

  /// One step for tests: fed the device token id `d_token` and `h_in`;
  /// afterwards Logits() holds the scored rows (vocabulary or shortlist),
  /// HiddenOut() the next hidden row and `d_next` (device) the proposal.
  [[nodiscard]] bool Step(const MtpTargetView& target,
                          const std::uint32_t* d_token, const float* h_in,
                          std::uint32_t pos, std::uint32_t* d_next,
                          hipStream_t stream, std::string* error_msg = nullptr);
  [[nodiscard]] const float* Logits() const noexcept;
  [[nodiscard]] std::size_t LogitCount() const noexcept;
  [[nodiscard]] const float* HiddenOut() const noexcept;

  /// Keeps every stage row of the steps that follow (a device-to-device copy
  /// per stage; off by default). A test turns it on, runs one step and reads
  /// TraceRows() to bisect a difference to a single stage.
  void SetTrace(bool enabled) noexcept;
  [[nodiscard]] const MtpStageRows& TraceRows() const noexcept;

private:
  struct Impl;
  explicit MtpGpu(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace superroc::models::gemma4::gpu

#endif  // SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_MTP_HPP_
