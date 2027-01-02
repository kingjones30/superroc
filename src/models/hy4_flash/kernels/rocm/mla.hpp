#ifndef SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_MLA_HPP_
#define SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_MLA_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace superroc::core {
enum class GgmlType : std::uint16_t;
}  // namespace superroc::core

/// Gated latent attention with learnable sinks.
///
/// A position's cache row is 576 halves: 512 latent values (normalized) and 64
/// key values with the rotation of their position. Keys and values of a head
/// are linear in the latent row, so the head's matrices are moved to the other
/// side: the query becomes a row of 576 (512 latent, 64 rotated), one product
/// with a cache row is one score, and the head's value matrix is applied once,
/// to the weighted sum of latent rows.
///
///   score(h, j) = dot(query[h], row[j]) / 16
///   p(h, j)     = exp(score(h, j)) / (sum_j exp(score(h, j)) + exp(sinks[h]))
///   lat[h][l]   = sum_j p(h, j) * row[j][l]                    l < 512
///   out[h][v]   = sigmoid(gate[h][v]) * sum_l v_b[h][v][l] * lat[h][l]
///
/// Rotation of 64 values at position (t, h, w): pair i < 32 is (x[2i],
/// x[2i+1]), its angle is p * theta^(-2i / 64) with p = h for i in 1, 4, ..,
/// 28, p = w for i in 2, 5, .., 29 and p = t for the others;
///   x'[2i] = x[2i] cos - x[2i+1] sin,  x'[2i+1] = x[2i+1] cos + x[2i] sin.
/// Text has the same number in all three.
///
/// Every pointer is a device pointer; launches are asynchronous on `stream`.
/// A launcher returns false, launching nothing, on an unusable argument, and
/// false after a launch error.
namespace superroc::models::hy4_flash::rocm {

inline constexpr std::uint32_t kMlaLatent = 512;
inline constexpr std::uint32_t kMlaRope = 64;
inline constexpr std::uint32_t kMlaRow = kMlaLatent + kMlaRope;
inline constexpr std::uint32_t kMlaNope = 192;
inline constexpr std::uint32_t kMlaHeadDim = 256;
inline constexpr std::uint32_t kMlaWindow = 512;
inline constexpr std::uint32_t kMlaListWidth = 2048;

/// rows[t] from kv_a[t] (576 floats): latent = rmsnorm(kv_a[t][0..512), 1e-5)
/// * norm, then the rotated rest. `pos` is [tokens][3].
bool MlaCacheRows(const float* kv_a, const float* norm, const std::int32_t* pos,
                  float theta, __half* rows, std::uint32_t tokens,
                  hipStream_t stream);

/// out[t][h] (576 floats) from q[t][h] (256 floats): latent part
/// out[l] = sum_d k_b[h][l][d] * q[d], d < 192, then q[192..256) rotated.
/// k_b is `heads` matrices of 512 rows of 192, stacked, in `type`.
bool MlaQueryRows(core::GgmlType type, const void* k_b, const float* q,
                  const std::int32_t* pos, float theta, std::uint32_t heads,
                  float* out, std::uint32_t tokens, hipStream_t stream);

/// Window attention, heads == 64. cache row r holds position first + r; token t
/// is row start + t and attends rows max(0, start + t - 511) .. start + t.
/// lat is [tokens][heads][512].
bool MlaAttendWindow(const float* query, const __half* cache,
                     const float* sinks, std::uint32_t heads,
                     std::uint32_t start, std::uint32_t tokens, float* lat,
                     hipStream_t stream);

/// Attention of the sparse layers, heads == 32. Row r of the cache is position
/// r; token t is position start + t. Without `index` it attends 0..start + t
/// (start + tokens <= 2048 then); with it the `counts[t]` rows named by
/// index[t][0 .. 2048).
bool MlaAttendRows(const float* query, const __half* cache, const float* sinks,
                   std::uint32_t heads, const std::int32_t* index,
                   const std::int32_t* counts, std::uint32_t start,
                   std::uint32_t tokens, float* lat, hipStream_t stream);

/// out[t][h * 256 + v] as above. v_b is `heads` matrices of 256 rows of 512,
/// stacked, in `type`; gate is [tokens][heads * 256] before the sigmoid.
bool MlaValueRows(core::GgmlType type, const void* v_b, const float* lat,
                  const float* gate, std::uint32_t heads, float* out,
                  std::uint32_t tokens, hipStream_t stream);

}  // namespace superroc::models::hy4_flash::rocm

#endif  // SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_MLA_HPP_
