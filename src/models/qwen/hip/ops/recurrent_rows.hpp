#pragma once

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/qwen/hip/ops/ssm.hpp"

namespace superroc::hip {

/// The recurrent state moves on this many rows at a time.
inline constexpr std::uint32_t kRecurrentStep = 8;
/// The most rows of one pass.
inline constexpr std::uint32_t kRecurrentPassRows = 8;
/// Rows of the log of what rows changed. A state lacks up to fifteen rows after
/// a pass and those that were kept of the next one when it moves on, and the
/// pass that moves it writes its own behind them. Heads that share a key read
/// it in groups of their own, which may start after the group that writes it:
/// none of these rows may lie on another.
inline constexpr std::uint32_t kRecurrentLogRows = 32;
static_assert(kRecurrentLogRows >=
              2 * kRecurrentStep - 1 + 2 * kRecurrentPassRows);

/// Where a layer's states stand: the pass begins at `position`, the state of
/// the recurrence lacks the rows from `state_at` on and the short
/// convolution's those from `conv_at` on. The logs have them.
struct RecurrentPlace {
  std::uint32_t position{0};
  std::uint32_t state_at{0};
  std::uint32_t conv_at{0};
};

/// The state that a row at `position` starts from, when it stood at `state_at`
/// before: it moves to every eighth position, eight rows late. So the values of
/// a row do not depend on how the rows before it were put into passes.
[[nodiscard]] constexpr std::uint32_t RecurrentStateAt(
    std::uint32_t state_at, std::uint32_t position) noexcept {
  const std::uint32_t block = position / kRecurrentStep * kRecurrentStep;
  return block > state_at + kRecurrentStep ? block - kRecurrentStep : state_at;
}

/// The recurrent half of a layer for the rows of a check pass or a step: the
/// short convolution, the recurrence, its output with norm and gate, and the
/// 8-bit copy of the output that a 4-bit matrix reads. The values are those of
/// LaunchSSMConvRecurrenceRows and a quantiser but for the last bits.
///
/// Writing a layer's state back takes longer than all the rest, so the state
/// stays where it is and a pass adds its rows to a log: what each of them
/// changed (key, delta, decay) and its inputs. A later pass reads the state
/// once and adds what the rows since then bring to its products, which takes a
/// few numbers per row. Rows that were dropped are not counted, and nothing has
/// to be undone. One pass in eight positions writes the state back,
/// RecurrentStateAt; the state after it still lacks eight rows and more, so
/// that a pass can be dropped.
///
/// Only for 32-bit states of 128 x 128 per head and a convolution over four
/// rows.
struct RecurrentRows {
  /// The pass: `rows` rows of the projections, gate and output.
  const float* qkv{nullptr};
  const float* alpha{nullptr};
  const float* beta{nullptr};
  std::size_t alpha_stride{0};
  const float* gate{nullptr};
  float* out{nullptr};
  std::int8_t* codes{nullptr};  // with `scales`, or null
  float* scales{nullptr};
  /// The same as blocks of two halves, the scale and the scaled sum of the
  /// codes, and 32 codes; or null.
  void* blocks{nullptr};
  std::uint32_t rows{0};
  /// From a row of the projections or the gate to the next; 0: they are packed.
  std::size_t qkv_stride{0};
  std::size_t gate_stride{0};
  /// The output is multiplied with the sigmoid of the gate instead of its SiLU.
  bool sigmoid_gate{false};
  /// The layer.
  const float* conv{nullptr};
  const float* decay{nullptr};
  const float* step{nullptr};
  const float* norm{nullptr};
  std::uint32_t key_heads{0};
  std::uint32_t heads{0};
  std::size_t qkv_size{0};
  /// The layer's states and its part of the logs: kSsmReplayCapacity rows of
  /// inputs, kRecurrentLogRows of RecurrentLogStride values.
  float* conv_state{nullptr};
  float* state{nullptr};
  float* log_qkv{nullptr};
  float* log_learned{nullptr};
  /// The convolution's state is three rows of channels, not four values each.
  bool conv_by_row{false};
  RecurrentPlace place;
  /// The place in GPU memory, for a recorded launch; `place` is not read then.
  const RecurrentPlace* live{nullptr};
  // Slots of the input log; a power of two.
  std::uint32_t slots{kSsmReplayCapacity};
};

/// A pass of all layers: the buffers of every recurrent layer.
struct RecurrentLogPass {
  float* conv{nullptr};
  float* state{nullptr};
  RecurrentPlace place;
  const RecurrentPlace* live{nullptr};
  // Log slots this pass may use; a power of two.
  std::uint32_t slots{kSsmReplayCapacity};
};

/// Values that a row leaves in RecurrentRows::log_learned: the unit keys, a
/// delta per value and a decay per head, and what the decays since leave of the
/// rows before it.
[[nodiscard]] constexpr std::size_t RecurrentLogStride(
    std::size_t key_heads, std::size_t heads) noexcept {
  return (key_heads + heads) * 128 + heads * 20 + (heads + 3) / 4 * 4;
}

/// SUPERROC_RECURRENT_ROWS=0 keeps the three launches.
[[nodiscard]] bool RecurrentRowsEnabled();

/// False, with nothing queued, for a pass the launch does not cover.
[[nodiscard]] bool TryLaunchRecurrentRows(const RecurrentRows& pass,
                                          hipStream_t stream);

/// Writes the layer's states back with all rows before `place.position`. Reads
/// of `layer` its heads, states, logs and place.
void LaunchRecurrentSettle(const RecurrentRows& layer, hipStream_t stream);

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)
