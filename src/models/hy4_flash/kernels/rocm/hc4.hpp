#ifndef SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_HC4_HPP_
#define SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_HC4_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

/// The four residual streams of Hy4 Flash, X[t][s][i], s < 4, i < 3072.
///
/// Read, for one token:
///   flat = X as 12288 values, r = 1 / sqrt(mean(flat^2) + 1e-5)
///   mix[k]  = r * sum_i fn[k][i] * flat[i]                     k < 8
///   pre[s]  = sigmoid(mix[s] * scale[0] + base[s]) + 1e-6
///   post[s] = 2 * sigmoid(mix[4 + s] * scale[1] + base[4 + s]) + 1e-6
///   y[i]    = sum_s pre[s] * X[s][i]
///   out[i]  = y[i] / sqrt(mean(y^2) + 1e-5) * norm[i]
/// Write, for one token, with the branch output u:
///   v[i]    = u[i] / sqrt(mean(u^2) + 1e-5) * u_norm[i]
///   X[s][i] = X[s][i] + post[s] * v[i]
/// All arithmetic is float32.
///
/// Every pointer is a device pointer; launches are asynchronous on `stream`.
/// A launcher returns false, launching nothing, on an unusable argument, and
/// false after a launch error.
namespace superroc::models::hy4_flash::rocm {

inline constexpr std::uint32_t kHc4Streams = 4;
inline constexpr std::uint32_t kHc4Hidden = 3072;

/// One site's mixing weights: fn[8][12288], base[8], scale[2], norm[3072].
struct Hc4Site {
  const float* fn;
  const float* base;
  const float* scale;
  const float* norm;
};

bool Hc4Read(const float* x, const Hc4Site& site, float* out, float* post,
             std::uint32_t tokens, hipStream_t stream);

bool Hc4Write(float* x, const float* post, const float* u, const float* u_norm,
              std::uint32_t tokens, hipStream_t stream);

/// Hc4Write followed by Hc4Read in one launch, the same values bit for bit.
/// `post` is read for the write and then holds the read's.
bool Hc4WriteRead(float* x, float* post, const float* u, const float* u_norm,
                  const Hc4Site& next, float* out, std::uint32_t tokens,
                  hipStream_t stream);

/// The head's read: fn[4][12288], base[4], scale[1] give pre[s] as above, then
/// out as above with the output norm. `x` holds `tokens` rows.
bool Hc4Head(const float* x, const float* fn, const float* base,
             const float* scale, const float* norm, float* out,
             std::uint32_t tokens, hipStream_t stream);

}  // namespace superroc::models::hy4_flash::rocm

#endif  // SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_HC4_HPP_
