#ifndef SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_ENGRAM_HPP_
#define SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_ENGRAM_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

/// Engram: what four layers add to the streams from a table of word pairs and
/// triples. e[t] is 16 table rows of 96 floats.
///
///   n[t][h]  = e[t][h] / sqrt(mean(e[t][h]^2) + 2^-23) * lookup_norm[h]
///   kv[t]    = engram_kv . n[t]  (15,360 values: keys of streams 0..3, value)
/// EngramApply, with b the bias rows:
///   key_s = kv[s] + b[s];  val = kv[4] + b[4];  rms(v) = sqrt(mean(v^2)+2^-23)
///   d_s   = sum_i gate[s][i] * (key_s[i] / rms(key_s)) * (X[s][i] / rms(X[s]))
///           / sqrt(3072)
///   g_s   = sigmoid(sign(d_s) * sqrt(max(|d_s|, 1e-6)))
///   m[i]  = pre_gamma[i] * val[i] / rms(val)
///   X[s][i] += (g_s + hc_scale[s][i]) * m[i]       only where live[t] != 0
/// The value projection is normalized with its bias; float32 throughout.
///
/// Every pointer is a device pointer; launches are asynchronous on `stream`.
/// A launcher returns false, launching nothing, on an unusable argument, and
/// false after a launch error.
namespace superroc::models::hy4_flash::rocm {

inline constexpr std::uint32_t kEngramHeads = 16;
inline constexpr std::uint32_t kEngramDim = 96;
inline constexpr std::uint32_t kEngramWidth = kEngramHeads * kEngramDim;

bool EngramNorm(const float* e, const float* lookup_norm, float* n,
                std::uint32_t tokens, hipStream_t stream);

struct EngramWeights {
  const float* kv_b;       ///< [5][3072]
  const float* gate;       ///< [4][3072]
  const float* pre_gamma;  ///< [3072]
  const float* hc_scale;   ///< [4][3072]
};

bool EngramApply(float* x, const float* kv, const EngramWeights& weights,
                 const std::uint8_t* live, std::uint32_t tokens,
                 hipStream_t stream);

}  // namespace superroc::models::hy4_flash::rocm

#endif  // SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_ENGRAM_HPP_
