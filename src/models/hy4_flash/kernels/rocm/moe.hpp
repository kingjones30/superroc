#ifndef SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_MOE_HPP_
#define SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_MOE_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace superroc::core {
enum class GgmlType : std::uint16_t;
}  // namespace superroc::core

/// The mixture: 512 experts in a latent space of 1,536, 16 for each token.
///
///   s[e]   = sigmoid(sum_i gate_inp[e][i] * a[i])              a: 3,072 floats
///   chosen = the 16 largest s[e] + bias[e]
///   w[c]   = 3.998 * s[e_c] / (sum_c s[e_c] + 1e-20)
///   g      = gate_e . z,  u = up_e . z                         z: 1,536 floats
///   h[j]   = silu(min(g[j], 10)) * clamp(u[j], -10, 10)        j < 1,536
///   out[i] = sum_c w[c] * (down_e . h)[i]
/// Expert e of a stack starts at e * 1536 * RowBytes(1536).
///
/// Every pointer is a device pointer; launches are asynchronous on `stream`.
/// A launcher returns false, launching nothing, on an unusable argument, and
/// false after a launch error.
namespace superroc::models::hy4_flash::rocm {

inline constexpr std::uint32_t kMoeExperts = 512;
inline constexpr std::uint32_t kMoeUsed = 16;
inline constexpr std::uint32_t kMoeRouterIn = 3072;
inline constexpr std::uint32_t kMoeWidth = 1536;
inline constexpr float kMoeScale = 3.998F;
inline constexpr float kMoeLimit = 10.0F;
/// The most rows of the decode kernels and of one prompt pass.
inline constexpr std::uint32_t kMoeDecodeRows = 8;
inline constexpr std::uint32_t kMoePromptRows = 2048;

/// ids[t][16] and weights[t][16].
bool MoeRouter(const float* a, const float* gate_inp, const float* bias,
               std::int32_t* ids, float* weights, std::uint32_t tokens,
               hipStream_t stream);

struct MoeStacks {
  core::GgmlType type;
  const void* gate;
  const void* up;
  const void* down;
};

/// One to kMoeDecodeRows rows. Every row equals the same row computed alone,
/// bit for bit. An expert that several rows use is read once.
bool MoeExpertsRows(const MoeStacks& experts, const float* z,
                    const std::int32_t* ids, const float* weights, float* out,
                    std::uint32_t tokens, hipStream_t stream);

/// Bytes of working memory a prompt pass of `tokens` rows needs.
std::size_t MoePromptWorkBytes(std::uint32_t tokens);

/// A prompt pass: rows are grouped by expert. 9 to kMoePromptRows rows.
bool MoeExpertsPrompt(const MoeStacks& experts, const float* z,
                      const std::int32_t* ids, const float* weights, float* out,
                      std::uint32_t tokens, void* work, hipStream_t stream);

/// The same pass with wider down-projection tiles: one read of an expert's
/// down weights serves up to 128 rows instead of 64, matching the 128-row
/// gate/up pair tiles. The rows of an expert are the same gathered rows in
/// the same order, so every row's products match MoeExpertsPrompt bit for
/// bit. Needs the same MoePromptWorkBytes working memory.
bool MoeExpertsPromptWide(const MoeStacks& experts, const float* z,
                          const std::int32_t* ids, const float* weights,
                          float* out, std::uint32_t tokens, void* work,
                          hipStream_t stream);

}  // namespace superroc::models::hy4_flash::rocm

#endif  // SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_MOE_HPP_
