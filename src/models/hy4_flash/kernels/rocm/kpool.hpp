#ifndef SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_KPOOL_HPP_
#define SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_KPOOL_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

/// The indexer of the sparse layers: which cache rows a query attends.
///
/// Four consecutive positions 4g .. 4g + 3 are group g. When all four are
/// there the group gets one key of 128 values:
///   key[p]  = rmsnorm(wk[p], 1e-5) * token_norm                (a token's key)
///   val[c]  = value . key[4g + c]                              c < 4
///   gat[c]  = gate . key[4g + c] + ape[c]
///   w[c][i] = exp(gat[c][i]) / sum_c exp(gat[c][i])            per channel i
///   k[i]    = sum_c w[c][i] * val[c][i]
///   k       = rmsnorm(k, 1e-5) * group_norm
/// and its last 64 values are rotated (mla.hpp) at the position of 4g.
/// A query at position P scores every group g < P / 4 (whole numbers):
///   score(g) = sum_h weight[h] * max(0, dot(q[h], k[g])) / sqrt(16 * 128)
/// and attends the positions of its 511 best groups and of its own group up to
/// itself: at most 2,048 rows.
///
/// Every pointer is a device pointer; launches are asynchronous on `stream`.
/// A launcher returns false, launching nothing, on an unusable argument, and
/// false after a launch error.
namespace superroc::models::hy4_flash::rocm {

inline constexpr std::uint32_t kKpoolHeads = 16;
inline constexpr std::uint32_t kKpoolDim = 128;
inline constexpr std::uint32_t kKpoolGroup = 4;
inline constexpr std::uint32_t kKpoolBest = 511;

/// keys[t] = rmsnorm(wk[t], 1e-5) * norm, float32.
bool KpoolTokenKeys(const float* wk, const float* norm, float* keys,
                    std::uint32_t tokens, hipStream_t stream);

/// Weights of the pooling, all float32: value[128][128] and gate[128][128]
/// (row = output), ape[4][128], norm[128].
struct KpoolWeights {
  const float* value;
  const float* gate;
  const float* ape;
  const float* norm;
};

/// groups[first_group + i] for i < count. keys row r is position
/// 4 * first_group + r; pos is [count][3], the first position of each group.
bool KpoolGroups(const float* keys, const KpoolWeights& weights,
                 const std::int32_t* pos, float theta, __half* groups,
                 std::uint32_t first_group, std::uint32_t count,
                 hipStream_t stream);

/// In place: the last 64 of the 128 values of each of the 16 heads of q[t] are
/// rotated at pos[t].
bool KpoolQueryRows(float* q, const std::int32_t* pos, float theta,
                    std::uint32_t tokens, hipStream_t stream);

/// out[t][h] = proj[h] . a[t] for the 16 heads, proj [16][3072].
bool KpoolWeightRows(const float* proj, const float* a, float* out,
                     std::uint32_t tokens, hipStream_t stream);

/// index[t][0 .. counts[t]) for the token at position start + t. A query with
/// at most 511 groups before its own takes them all. The order in a row is not
/// specified; equal scores may be taken either way.
/// `work` holds (start + tokens) / 4 + 1 floats for every token.
bool KpoolSelect(const float* q, const float* weight, const __half* groups,
                 std::uint32_t start, std::uint32_t tokens, float* work,
                 std::int32_t* index, std::int32_t* counts, hipStream_t stream);

}  // namespace superroc::models::hy4_flash::rocm

#endif  // SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_KPOOL_HPP_
