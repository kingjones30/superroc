#ifndef SUPERROC_MODELS_FLINT_HIP_FLINT_MATRIX_ATTENTION_HPP_
#define SUPERROC_MODELS_FLINT_HIP_FLINT_MATRIX_ATTENTION_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace superroc::hip {

/// The kernel below is on unless SUPERROC_FLINT_ATTN_MATRIX=0. Read once.
[[nodiscard]] bool FlintMatrixRowsOn() noexcept;

/// Splits a head's partial results come in: as many as fill the GPU, at most
/// the caller's n_splits, which its scratch holds.
[[nodiscard]] std::uint32_t FlintMatrixRowsSplits(
    std::uint32_t num_kv_heads, std::uint32_t n_splits) noexcept;

/// `rows` consecutive positions of one layer, from *d_pos on.
struct FlintMatrixRows {
  const float* q{nullptr};   ///< [row][head][head_dim]
  const __half* k{nullptr};  ///< [position % context][KV head][head_dim]
  const __half* v{nullptr};
  /// The entries of a ring that the rows' own keys have replaced, as
  /// [row][KV head][head_dim]; null where the planes still hold them.
  const __half* old_k{nullptr};
  const __half* old_v{nullptr};
  float* partial{nullptr};
  const std::uint32_t* d_pos{nullptr};
  std::uint32_t rows{0};
  std::uint32_t splits{0};
  std::uint32_t window{0};  ///< keys a row sees, its own included; 0: all
  std::uint32_t context{0};
  std::uint32_t heads{0};
  std::uint32_t kv_heads{0};
  std::uint32_t head_dim{0};
};

/// Attention of the rows over their keys, on the matrix unit. `partial`
/// receives, for each row, head and split, the largest score, the sum of the
/// weights taken against it and the weighted values: what the split combine
/// step of the decode attention reads. Returns false, with nothing launched,
/// for a shape it does not take (128 values a head, 8 or 16 query heads per KV
/// head) or under SUPERROC_FLINT_ATTN_MATRIX=0.
[[nodiscard]] bool LaunchFlintMatrixRows(const FlintMatrixRows& x,
                                         hipStream_t stream);

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_FLINT_HIP_FLINT_MATRIX_ATTENTION_HPP_
