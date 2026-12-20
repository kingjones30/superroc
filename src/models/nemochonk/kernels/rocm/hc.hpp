#ifndef SUPERROC_MODELS_NEMOCHONK_KERNELS_ROCM_HC_HPP_
#define SUPERROC_MODELS_NEMOCHONK_KERNELS_ROCM_HC_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

/// Hyper-connection stream kernels for the trunk.
///
/// A token carries three residual streams, X[t][s][i], s < 3, i < hidden.
/// The read folds the streams into one vector with learned per-stream
/// weights and then normalizes:
///
///   read(w, g)[t][i] = rmsnorm_i(sum_s w[s] * X[t][s][i]) * g[i]
///
/// The write mixes the three streams with a learned 3x3 matrix, adds the
/// block output to each stream and leaves the result in place:
///
///   write(M, w, u): X'[t][s][i] = sum_k M[s*3 + k] * X[t][k][i] + w[s] * u[t][i]
///
/// Every pointer is
/// a device pointer, the arithmetic is float32, and the launches are
/// asynchronous on `stream`. `hidden` may be any non-zero width for the
/// generic path; the model's 3,072-wide rows take the vector path.
/// A launcher returns false, launching nothing, when an argument is
/// unusable, and false when the launch itself reports an error.
namespace superroc::models::nemochonk::rocm {

inline constexpr std::uint32_t kHcStreams = 3;
inline constexpr std::uint32_t kHcHidden = 3072;

/// out[t][i] = rmsnorm_i(sum_s w[s] * x[t][s][i]) * g[i], eps under the root.
bool HcRead(const float* x, const float* w, const float* g, float* out,
            std::uint32_t tokens, std::uint32_t hidden, float eps,
            hipStream_t stream);

/// The same read twice over one pass of x: out0 with (w0, g0) and out1 with
/// (w1, g1). Reads each x element once; both norms reduce independently.
bool HcRead2(const float* x, const float* w0, const float* g0, float* out0,
             const float* w1, const float* g1, float* out1,
             std::uint32_t tokens, std::uint32_t hidden, float eps,
             hipStream_t stream);

/// In-place stream update: x[t][s][i] = sum_k mix[s*3 + k] * x[t][k][i] +
/// w[s] * u[t][i]. `mix` holds the nine matrix elements row-major, `w` the
/// three injection weights, `u` the block output [tokens][hidden].
bool HcWrite(float* x, const float* mix, const float* w, const float* u,
             std::uint32_t tokens, std::uint32_t hidden, hipStream_t stream);

/// Fused write + read in one launch: the stream update of HcWrite followed by
/// the normalized read of HcRead, with the updated streams kept in registers
/// between the two (the model width takes this path; other widths fall back to
/// the two separate launches). Same arithmetic as HcWrite then HcRead.
/// When `residual` is non-null, the write uses u[t][i] + residual[t][i] (one
/// fp32 add per element), the same value an elementwise add would leave in u
/// before HcWrite.
bool HcWriteRead(float* x, const float* mix, const float* inject,
                 const float* u, const float* rw, const float* rg, float* out,
                 std::uint32_t tokens, std::uint32_t hidden, float eps,
                 hipStream_t stream, const float* residual = nullptr);

/// Fused write + paired read in one launch: HcWrite followed by HcRead2.
bool HcWriteRead2(float* x, const float* mix, const float* inject,
                  const float* u, const float* rw0, const float* rg0,
                  float* out0, const float* rw1, const float* rg1,
                  float* out1, std::uint32_t tokens, std::uint32_t hidden,
                  float eps, hipStream_t stream,
                  const float* residual = nullptr);

}  // namespace superroc::models::nemochonk::rocm

#endif  // SUPERROC_MODELS_NEMOCHONK_KERNELS_ROCM_HC_HPP_
