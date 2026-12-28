// One-pass attention over the whole conversation for Inkling's reply steps and
// check passes (see inkling2_full_attention.hip).
#ifndef SUPERROC_MODELS_INKLING2_HIP_INKLING2_FULL_ATTENTION_HPP_
#define SUPERROC_MODELS_INKLING2_HIP_INKLING2_FULL_ATTENTION_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace superroc::hip {

/// Rows pos0 .. pos0 + rows - 1 over the keys up to their own position.
/// Strides are in floats and unused with one row.
struct Inkling2FullAttention {
  const float* q{nullptr};
  std::uint32_t q_stride{0};
  /// int8 shadow of the planes [kv head][plane row][head_dim] with one scale
  /// per [kv head][plane row]; rows [0, pos0 + rows) must be there.
  const std::int8_t* k{nullptr};
  const std::int8_t* v{nullptr};
  const float* k_scale{nullptr};
  const float* v_scale{nullptr};
  const float* table{nullptr};  ///< bias [extent + 1][heads] of each row
  std::uint32_t table_stride{0};
  const float* gate{nullptr};  ///< null: none
  std::uint32_t gate_stride{0};
  float* partials{nullptr};  ///< Inkling2DattnV2PartialsElements a row
  std::uint32_t partials_stride{0};
  float* out{nullptr};
  std::uint32_t out_stride{0};
  /// One row only: its output in the 8-bit block format as well.
  std::int8_t* codes{nullptr};
  float* deltas{nullptr};
  std::uint32_t heads{0};
  std::uint32_t kv_heads{0};
  std::uint32_t head_dim{0};
  std::uint32_t plane_rows{0};
  std::uint32_t pos0{0};
  std::uint32_t extent{0};
  std::uint32_t rows{1};
};

/// False, and nothing launched, for a shape it does not serve or with
/// SUPERROC_INK_FULL_ONEPASS=0. A row's bits do not depend on `rows`.
bool LaunchInkling2FullAttentionRows(const Inkling2FullAttention& x,
                                     hipStream_t stream);

/// Rows pos0 .. pos0 + rows - 1 of a layer with a window. Same fields as
/// Inkling2FullAttention, with half-precision planes and no scales.
struct Inkling2WindowAttention {
  const float* q{nullptr};
  std::uint32_t q_stride{0};
  /// Planes [kv head][plane row][head_dim]; position t lies in plane row
  /// t % plane_rows.
  const __half* k{nullptr};
  const __half* v{nullptr};
  const float* table{nullptr};  ///< bias [extent + 1][heads] of each row
  std::uint32_t table_stride{0};
  const float* gate{nullptr};  ///< null: none
  std::uint32_t gate_stride{0};
  float* partials{nullptr};  ///< Inkling2DattnV2PartialsElements a row
  std::uint32_t partials_stride{0};
  float* out{nullptr};
  std::uint32_t out_stride{0};
  /// One row only: its output in the 8-bit block format as well.
  std::int8_t* codes{nullptr};
  float* deltas{nullptr};
  std::uint32_t heads{0};
  std::uint32_t kv_heads{0};
  std::uint32_t head_dim{0};
  std::uint32_t plane_rows{0};
  std::uint32_t pos0{0};
  std::uint32_t extent{0};
  std::uint32_t rows{1};
  std::uint32_t window{0};  ///< keys a row sees, itself included
};

/// SUPERROC_INK_WINDOW_ONEPASS, read once: 0 keeps the kernels that read the
/// keys for the scores and the values after them.
bool Inkling2WindowAttentionOn();

/// False, and nothing launched, for a shape it does not serve or with the
/// switch off. A row's bits do not depend on `rows`.
bool LaunchInkling2WindowAttentionRows(const Inkling2WindowAttention& x,
                                       hipStream_t stream);

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
#endif  // SUPERROC_MODELS_INKLING2_HIP_INKLING2_FULL_ATTENTION_HPP_
