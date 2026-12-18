// gemma4_kernels.hpp — shared types of the gemma4 GPU operators.
//
// The state layout is the one of docs/models/gemma4 CONTRACT section 2:
// sliding blocks keep K and V in an F16 ring of `rows` rows (window 1024 +
// prompt chunk 2048 = 3072), position p in row p % rows; full blocks keep only
// the weightless-normed V-hat [position][kv head][512] in F16 (layout L1) and
// form K = rope(V-hat * k_norm) on read.
//
// Every launcher returns a Gemma4Status and checks its pointers and sizes
// before it launches. Pointers are device pointers unless the name says host.

#ifndef SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_KERNELS_HPP_
#define SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_KERNELS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace superroc::models::gemma4::gpu {

enum class Gemma4Status : int {
  kOk = 0,
  kBadArgument = 1,
  kLaunchFailed = 2,
  kNotImplemented = 3,
};

/// Storage type of a weight matrix as the kernels see it (the GgmlType
/// value; Q8_0_ROCMFPX is repacked to Q8_0 at load).
enum class Gemma4WeightType : int {
  kQ8_0 = 8,
  kQ4_0Rocmfp4 = 100,
  kQ4_0Rocmfp4Fast = 101,
};

/// One sliding block's ring: K and V planes, each [rows][kv_heads][head_dim]
/// F16, row-major.
struct Gemma4RingView {
  std::uint16_t* k{nullptr};
  std::uint16_t* v{nullptr};
  std::uint32_t rows{0};      ///< 3072
  std::uint32_t kv_heads{0};  ///< 8
  std::uint32_t head_dim{0};  ///< 256
  std::uint32_t window{0};    ///< 1024
};

/// One full block's V-hat plane [capacity][kv_heads][head_dim] F16.
struct Gemma4FullPlaneView {
  std::uint16_t* vhat{nullptr};
  std::uint32_t capacity{0};  ///< positions the session can hold
  std::uint32_t kv_heads{0};  ///< 2
  std::uint32_t head_dim{0};  ///< 512
};

/// NEOX RoPE of one head: pairs (i, i + head_dim / 2), angle_i computed as
/// the running product: theta_0 = position, theta_{i+1} = theta_i *
/// base^(-2 / head_dim) in f32, applied angle = theta_i / factor_i
/// (factor 1 when `factors` is null).
struct Gemma4RopeParams {
  float base{0.0F};               ///< 1e4 sliding, 1e6 full
  const float* factors{nullptr};  ///< head_dim / 2 entries or null
  std::uint32_t head_dim{0};
};

/// Router GEMV of n input rows against one F32 weight matrix [m][k]
/// (m = experts, k = hidden), one launch: y[r][i] = dot(w[i], x[r]).
/// Every row is bit-identical to superroc::hip::LaunchGEMV of that row
/// with an F32 tensor (the FastGEMVBlockKernel F32 path, launched with the
/// block size of the qwen decode baseline route for k).
Gemma4Status Gemma4RouterVerifyRows(const float* w, const float* x,
                                    std::uint32_t k, std::uint32_t m,
                                    std::uint32_t n, float* y,
                                    hipStream_t stream);

/// Dense GELU feed-forward of n_rows rows (1..16) reading gate, up and down
/// once per chunk of up to 8 rows, with the union plan and combine launches
/// removed: the plan of the one pseudo-expert (id 0, weight 1) is a constant
/// identity map and the down kernel writes y directly. Every row is
/// bit-identical to Gemma4DenseGeluVerify of that row. kBadArgument
/// (nothing queued) when the geometry is not covered, so the caller can
/// fall back to Gemma4DenseGeluVerify / Gemma4DenseGeluDecode.
Gemma4Status Gemma4DenseGeluVerifyFast(Gemma4WeightType type, const void* gate,
                                       const void* up, const void* down,
                                       const float* x, std::uint32_t n_rows,
                                       std::uint32_t k, std::uint32_t n_ff,
                                       float* y, hipStream_t stream);

}  // namespace superroc::models::gemma4::gpu

#endif  // SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_KERNELS_HPP_
