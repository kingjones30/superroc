#ifndef SUPERROC_MODELS_NEMOCHONK_KERNELS_ROCM_HC_HPP_
#define SUPERROC_MODELS_NEMOCHONK_KERNELS_ROCM_HC_HPP_

#include <hip/hip_fp16.h>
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
///   write(M, w, u): X'[t][s][i] = sum_k M[s*3 + k] * X[t][k][i] + w[s] *
///   u[t][i]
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
/// With `bf16` the streams at `x` are bfloat16 at the same element offsets
/// (the model width only); the read outputs stay F32.
bool HcRead(const float* x, const float* w, const float* g, float* out,
            std::uint32_t tokens, std::uint32_t hidden, float eps,
            hipStream_t stream, bool bf16 = false);

/// The same read twice over one pass of x: out0 with (w0, g0) and out1 with
/// (w1, g1). Reads each x element once; both norms reduce independently.
bool HcRead2(const float* x, const float* w0, const float* g0, float* out0,
             const float* w1, const float* g1, float* out1,
             std::uint32_t tokens, std::uint32_t hidden, float eps,
             hipStream_t stream, bool bf16 = false);

/// In-place stream update: x[t][s][i] = sum_k mix[s*3 + k] * x[t][k][i] +
/// w[s] * u[t][i]. `mix` holds the nine matrix elements row-major, `w` the
/// three injection weights, `u` the block output [tokens][hidden].
/// With `bf16` the streams are stored rounded to bfloat16 (model width only).
bool HcWrite(float* x, const float* mix, const float* w, const float* u,
             std::uint32_t tokens, std::uint32_t hidden, hipStream_t stream,
             bool bf16 = false);

/// Packs F32 streams in place into bfloat16 in the first half of the same
/// buffer (same element offsets, half the bytes). Model width only.
bool HcStreamsPackBf16(float* x, std::uint32_t tokens, std::uint32_t hidden,
                       hipStream_t stream);

/// Expands one token's three bfloat16 streams to F32 at `out` [3][hidden].
bool HcStreamRowUnpackBf16(const float* x, float* out, std::uint32_t token,
                           std::uint32_t hidden, hipStream_t stream);

/// Fused write + read in one launch: the stream update of HcWrite followed by
/// the normalized read of HcRead, with the updated streams kept in registers
/// between the two (the model width takes this path; other widths fall back to
/// the two separate launches). Same arithmetic as HcWrite then HcRead.
/// When `residual` is non-null, the write uses u[t][i] + residual[t][i] (one
/// fp32 add per element), the same value an elementwise add would leave in u
/// before HcWrite. With `half` the row at `out` is tokens * hidden HALVES (the
/// rounding of CastToFp16Vec8), for a caller that reads no floats there; only
/// the model width can do that.
bool HcWriteRead(float* x, const float* mix, const float* inject,
                 const float* u, const float* rw, const float* rg, float* out,
                 std::uint32_t tokens, std::uint32_t hidden, float eps,
                 hipStream_t stream, const float* residual = nullptr,
                 bool half = false, bool bf16 = false);

/// Fused write + paired read in one launch: HcWrite followed by HcRead2.
/// `half` is about out0; out1 stays floats. `out1_half` receives the same row
/// as halves beside them, for readers of either; the model width only.
bool HcWriteRead2(float* x, const float* mix, const float* inject,
                  const float* u, const float* rw0, const float* rg0,
                  float* out0, const float* rw1, const float* rg1, float* out1,
                  std::uint32_t tokens, std::uint32_t hidden, float eps,
                  hipStream_t stream, const float* residual = nullptr,
                  bool half = false, __half* out1_half = nullptr,
                  bool bf16 = false);

}  // namespace superroc::models::nemochonk::rocm

#endif  // SUPERROC_MODELS_NEMOCHONK_KERNELS_ROCM_HC_HPP_
