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
//
// ObserveEmitted counts, over the last 64 verified tokens, how many are
// absent from that list. At kDraftMissLimit the step scores the full head; at
// kDraftMissReturn or fewer it returns to the list. The count is tokens,
// never a clock. ResetDraftMode clears it at request start. The tokens of the
// conversation join the list (NoteContext), so a word misses once.

#ifndef SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_MTP_HPP_
#define SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_MTP_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/gemma4/hip/gemma4_kernels.hpp"
#include "src/models/gemma4/mtp.hpp"

namespace superroc::models::gemma4::gpu {

/// Tokens in the miss window, how many of them must be absent from the active
/// list before the drafter scores the full head, and how few let it return.
/// On the 26B model a step with the full head takes 1.4 ms longer, which a
/// round of three drafts earns back from about ten misses on.
inline constexpr std::uint32_t kDraftMissWindow = 64;
inline constexpr std::uint32_t kDraftMissLimit = 10;
inline constexpr std::uint32_t kDraftMissReturn = 4;
/// Rows the list can take from the text itself (NoteContext).
inline constexpr std::uint32_t kDraftContextRows = 4096;
/// DraftModeState::mode. List scores the shortlist; full scores every row.
inline constexpr std::uint8_t kDraftModeList = 0;
inline constexpr std::uint8_t kDraftModeFull = 1;

/// POD a snapshot can carry: miss flags of the recent verified tokens
/// (`window` is a ring; `count` is how many tokens have been observed),
/// and which head the next step scores.
struct DraftModeState {
  std::uint8_t window[kDraftMissWindow];
  std::uint32_t count{0};
  std::uint8_t mode{kDraftModeList};
  std::uint8_t pad[3]{};
};

static_assert(std::is_standard_layout_v<DraftModeState>);
static_assert(std::is_trivially_copyable_v<DraftModeState>);

inline void DraftModeReset(DraftModeState* state) noexcept {
  if (state != nullptr) {
    *state = DraftModeState{};
  }
}

/// How many of the last min(count, 64) observed tokens were misses.
inline std::uint32_t DraftModeMisses(const DraftModeState& state) noexcept {
  const std::uint32_t filled =
      state.count < kDraftMissWindow ? state.count : kDraftMissWindow;
  std::uint32_t misses = 0;
  for (std::uint32_t i = 0; i < filled; ++i) {
    const std::uint32_t slot = (state.count - filled + i) % kDraftMissWindow;
    misses += state.window[slot];
  }
  return misses;
}

/// One verified token. `miss` is true when the token is not in the list.
inline void DraftModePush(DraftModeState* state, bool miss) noexcept {
  if (state == nullptr) {
    return;
  }
  const std::uint32_t slot = state->count % kDraftMissWindow;
  state->window[slot] = miss ? static_cast<std::uint8_t>(1) : 0;
  state->count += 1;
  const std::uint32_t filled =
      state->count < kDraftMissWindow ? state->count : kDraftMissWindow;
  const std::uint32_t misses = DraftModeMisses(*state);
  if (state->mode == kDraftModeList) {
    if (misses >= kDraftMissLimit) {
      state->mode = kDraftModeFull;
    }
  } else if (filled == kDraftMissWindow && misses <= kDraftMissReturn) {
    state->mode = kDraftModeList;
  }
}

/// `miss[i] != 0` means that verified token is absent from the list.
inline void DraftModeObserve(DraftModeState* state, const std::uint8_t* miss,
                             std::uint32_t n) noexcept {
  if (state == nullptr || miss == nullptr) {
    return;
  }
  for (std::uint32_t i = 0; i < n; ++i) {
    DraftModePush(state, miss[i] != 0);
  }
}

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
  /// restores the full head. The list stays the membership test for misses
  /// while a fallback step is scoring the full head.
  [[nodiscard]] bool SetShortlist(const std::vector<std::int32_t>& ids,
                                  std::string* error_msg = nullptr);

  /// Records `n` verified (emitted) token ids against the active list.
  /// kDraftMissLimit misses inside the last 64 score the full head;
  /// kDraftMissReturn or fewer return to the list. A no-op when the fallback
  /// is off or no list is armed (the full head has no misses). A token that
  /// missed joins the list as in NoteContext.
  void ObserveEmitted(const std::int32_t* tokens, std::uint32_t n);

  /// Tokens of the conversation: those outside the list join it, because names
  /// and identifiers of a text come back in the reply. At most
  /// kDraftContextRows of them; when a text brings more, the list starts over
  /// with the newest. Proposals only: the target verifies every token. The
  /// rows are copied when the next draft step runs.
  void NoteContext(std::span<const std::int32_t> tokens);

  /// A new conversation begins, or another one from its saved state; its
  /// tokens follow through NoteContext.
  void BeginContext() noexcept;
  /// Takes the words of earlier conversations off the list and empties the
  /// window: the proposals are then the ones of a program that read this
  /// conversation alone. A sampled reply draws again for every proposal, so a
  /// request with a seed needs this before its first draft.
  void KeepThisContext();

  /// List mode and an empty window. The caller uses this at request start
  /// and when it resets the engine.
  void ResetDraftMode() noexcept;
  [[nodiscard]] DraftModeState SaveDraftMode() const;
  void RestoreDraftMode(const DraftModeState& state) noexcept;

  /// Measurement switch. Off keeps the armed head for the whole request.
  void SetDraftFallback(bool enabled) noexcept;
  [[nodiscard]] bool DraftFallbackEnabled() const noexcept;
  [[nodiscard]] bool ShortlistActive() const noexcept;

  /// Clears the device time recorded by Draft().
  void ResetStepTime() noexcept;
  /// Sum of device milliseconds Draft() has recorded since the reset, and
  /// the number of steps in that sum.
  [[nodiscard]] double StepTimeMs() const noexcept;
  [[nodiscard]] std::uint64_t StepTimeCount() const noexcept;

  /// A chain of `depth` draft steps at query position `pos` (>= 1): the first
  /// step is fed `token` and `h_in` (device, target hidden floats); writes
  /// the proposals to `out` (host, depth ids). Synchronizes `stream` once.
  /// With `probability` (host, depth floats) every step also reports the
  /// probability of its proposal under the draft head. With `stop_below` above
  /// zero, too, the chain synchronizes after each of its first `looks` steps
  /// and ends there when the proposal is less likely than that; `drafted`
  /// receives the steps that ran.
  /// With `draw` (then `probability` must be set and the chain looks after
  /// every step) each step's score row is copied to the host with the token
  /// copy, and the proposal is `(*draw)(scores, map)`: the step's row
  /// (`LogitCount()` floats) and the shortlist's token ids on the host when
  /// scoring the list, empty when scoring the full head. A step whose best
  /// token is below `stop_below` ends the chain in front of that token: it
  /// is neither drawn nor reported. Without `draw` nothing changes, not even
  /// the order of the copies.
  [[nodiscard]] bool Draft(
      const MtpTargetView& target, std::int32_t token, const float* h_in,
      std::uint32_t pos, std::uint32_t depth, std::int32_t* out,
      hipStream_t stream, std::string* error_msg = nullptr,
      float* probability = nullptr, float stop_below = 0.0F,
      std::uint32_t* drafted = nullptr, std::uint32_t looks = UINT32_MAX,
      const std::function<std::int32_t(std::span<const float> scores,
                                       std::span<const std::uint32_t> map)>*
          draw = nullptr);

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
