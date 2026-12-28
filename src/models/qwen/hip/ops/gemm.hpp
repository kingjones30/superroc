#ifndef SUPERROC_MODELS_QWEN_HIP_OPS_GEMM_HPP_
#define SUPERROC_MODELS_QWEN_HIP_OPS_GEMM_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/gemm_route.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include "src/core/hip/split_head.hpp"

namespace superroc::hip {

struct HipblasLtDispatchInfo {
  int algorithm_id{-1};
  std::string solution_name;
  std::string kernel_name;
  std::string plan_source{"heuristic"};
  std::string persistent_cache_status{"disabled"};
  std::size_t workspace_bytes{0};
  double plan_resolution_us{0.0};
  bool plan_cache_hit{false};
};

struct HipblasLtGemmOptions {
  std::string plan_database_path;
  std::size_t tuning_workspace_bytes{0};
  bool ignore_environment{false};
};

struct HipblasLtTuningOptions {
  std::uint32_t warmup{2};
  std::uint32_t repetitions{5};
  std::size_t max_algorithms{64};
};

struct HipblasLtTuningResult {
  int algorithm_id{-1};
  int heuristic_algorithm_id{-1};
  std::string solution_name;
  std::string kernel_name;
  std::size_t workspace_bytes{0};
  double median_us{0.0};
  double heuristic_median_us{0.0};
  double verified_speedup{1.0};
  std::size_t supported_algorithms{0};
  std::size_t measured_algorithms{0};
  bool retained_tuned_algorithm{false};
};

/// Cached hipBLASLt BF16 GEMM plans for prompt-processing projections.
class HipblasLtGemm {
public:
  explicit HipblasLtGemm(HipblasLtGemmOptions options = {});
  ~HipblasLtGemm();

  HipblasLtGemm(const HipblasLtGemm&) = delete;
  HipblasLtGemm& operator=(const HipblasLtGemm&) = delete;
  HipblasLtGemm(HipblasLtGemm&&) noexcept;
  HipblasLtGemm& operator=(HipblasLtGemm&&) noexcept;

  /// Computes Y[B, M] = X_bf16[B, K] * A_bf16[M, K]^T.
  /// Returns false when hipBLASLt cannot provide a supported plan.
  [[nodiscard]] bool RunBf16(const void* a_bf16, const void* x_bf16, float* y,
                             std::size_t batch_size, std::size_t m,
                             std::size_t k, hipStream_t stream = nullptr,
                             HipblasLtDispatchInfo* dispatch_info = nullptr);

  /// Benchmarks supported algorithms, installs the fastest plan, and retains
  /// it for SavePlans(). Buffers must use the same layout as RunBf16().
  [[nodiscard]] bool TuneBf16(const void* a_bf16, const void* x_bf16, float* y,
                              std::size_t batch_size, std::size_t m,
                              std::size_t k,
                              const HipblasLtTuningOptions& options,
                              HipblasLtTuningResult* result,
                              hipStream_t stream = nullptr);

  /// Atomically writes all resolved plans using the current hardware/ROCm key.
  [[nodiscard]] bool SavePlans(const std::string& path,
                               std::string* error = nullptr) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Computes Matrix-Vector Multiplication: y = A * x
/// Supports both F32 and BF16 weights A.
void LaunchGEMV(
    const void* A, core::GgmlType a_type, const float* x, float* y,
    std::size_t M, std::size_t K, hipStream_t stream = nullptr,
    models::qwen::QwenGemmMode mode = models::qwen::QwenGemmMode::kHipDecode);

/// Each packed F32 row has the same reduction tree as a separate LaunchGEMV.
/// False means no work was submitted. Valid widths are two through eight.
bool TryLaunchExactF32Rows(const void* A, const float* x, float* y,
                           std::size_t rows, std::size_t M, std::size_t K,
                           hipStream_t stream);

/// y[r] = A * x[r] for `rows` packed rows with the kernels of a verify pass,
/// which read A once for several rows where its type has such a kernel. For
/// the packed FP4 types every row equals LaunchGEMV of that row bit for bit;
/// the other types agree within rounding.
void LaunchSharedRowsGEMV(const void* A, core::GgmlType a_type, const float* x,
                          float* y, std::size_t rows, std::size_t M,
                          std::size_t K, hipStream_t stream);

/// opt-c1xx-q8k-gemv: computes y = A * x where A is stored as block_q8_K
/// ({ float d; int8_t qs[256]; int16_t bsums[16]; }, QK_K=256). The dot runs
/// at Q8 (activation quantized to int8, integer MAC, single fp scale at block
/// end); weights are not dequantized to fp16. Requires K % 256 == 0.
void LaunchQ8KBlockGEMV(const void* A, core::GgmlType type, const float* x,
                        float* y, std::size_t M, std::size_t K,
                        hipStream_t stream = nullptr);

/// Three Q8_0 GEMVs over the same input x (y_i = A_i * x), one launch, with
/// the same per-output arithmetic as LaunchQ8KBlockGEMV for an even M.
/// Returns false (nothing launched) unless every type is Q8_0, every M is
/// even and K % 32 == 0.
bool TryLaunchQ8_0Gemv3(const void* const a[3], const core::GgmlType type[3],
                        float* const y[3], const std::size_t m[3],
                        const float* x, std::size_t K,
                        hipStream_t stream = nullptr);

/// Dequantizes a block_q8_K weight region ({ float d; int8_t qs[256]; int16_t
/// bsums[16]; }, QK=256) into a BF16 scratch buffer for the prefill hipblas
/// GEMM path (opt-c162-q8k-prefill-dequant). hipBLAS cannot consume Q8_K
/// blocks, so prefill dequantizes to BF16 and runs the GF16 GEMM on the
/// scratch. out[b*256 + j] = (hip_bfloat16)(d * qs[j]) per block, matching the
/// CPU DequantizeQ8_K oracle. Requires n_elems % 256 == 0.
void LaunchDequantizeQ8KToBf16(const void* w, hip_bfloat16* out,
                               std::size_t n_elems,
                               hipStream_t stream = nullptr);

/// Type-dispatched dequantize-to-BF16 for the prefill hipblas GEMM path
/// (opt-c162-q8k-prefill-dequant). Converts a quantized weight region
/// (block_q8_0, block_q5_K, block_q6_K, block_q8_K) into a BF16 scratch
/// buffer. out[b*qk + j] = (hip_bfloat16)(per_value_dequant(block[b], j)) per
/// block, matching the CPU DequantizeQ8_0/Q5_K/Q6_K/Q8_K oracles. Q8_0 uses
/// QK=32, Q5_K/Q6_K/Q8_K use QK=256; requires n_elems to be a whole number of
/// blocks. Unsupported types are a no-op.
namespace detail {

/// Launches the exact wave64 kernel for measured Qwen27B verification shapes.
/// Returns false without launching for other widths, shapes and formats.
[[nodiscard]] bool TryLaunchKQuantSmallBatchWave64(
    core::GgmlType type, const void* w, const float* x, float* y,
    std::size_t batch, std::size_t m, std::size_t k, hipStream_t stream,
    std::size_t groups = 1);

[[nodiscard]] bool TryLaunchQ8SmallBatchWave64(const void* w, const float* x,
                                               float* y, std::size_t batch,
                                               std::size_t m, std::size_t k,
                                               hipStream_t stream,
                                               std::size_t groups = 1);

/// Exact BF16 projection for selected shared widths; the caller selects shapes.
[[nodiscard]] bool TryLaunchBf16SmallBatchWave64(const void* w, const float* x,
                                                 float* y, std::size_t batch,
                                                 std::size_t m, std::size_t k,
                                                 hipStream_t stream,
                                                 std::size_t groups = 1);

/// opt-q4kxl: true for the formats that run natively through the K-quant GPU
/// kernels -- the blocked WMMA GEMM at prefill batch, the exact shared-weight
/// kernel at draft width, and the routing and activation-fusion gates that feed
/// them. That is everything with a DecodeQuantSub16 implementation except Q8_0
/// (which keeps its own untouched kernels) and Q8_K (whose row layout carries
/// block sums the WMMA staging does not use).
///
/// The name says Wmma for the kernel it was introduced for; the predicate is
/// now the general "decoded in-kernel from packed form" test.
[[nodiscard]] constexpr bool IsNativeWmmaQuant(core::GgmlType type) noexcept {
  switch (type) {
    case core::GgmlType::kQ4_K:
    case core::GgmlType::kQ5_K:
    case core::GgmlType::kQ6_K:
    case core::GgmlType::kQ3_K:
    case core::GgmlType::kIQ4_NL:
    case core::GgmlType::kIQ4_XS:
    case core::GgmlType::kIQ3_S:
    case core::GgmlType::kQ4_0_ROCMFP4:
    case core::GgmlType::kQ4_0_ROCMFP4_FAST:
      return true;
    default:
      return false;
  }
}

}  // namespace detail

void LaunchDequantizeToBf16(core::GgmlType type, const void* w,
                            hip_bfloat16* out, std::size_t n_elems,
                            hipStream_t stream = nullptr);

/// Directly computes Y[B, M] = X_bf16[B, K] * W_quant[M, K]^T on quantized
/// weights (block_q8_0 / block_q8_K / block_q5_K / block_q6_K) with NO
/// dequantize-to-BF16 and NO BF16 GEMM (opt-c162-prefill-quant-direct). Each
/// output row is computed by one warp reading the quant blocks directly.
void LaunchBatchedQuantGEMM(core::GgmlType type, const void* w,
                            const void* bf16_x, float* y, std::size_t batch,
                            std::size_t m, std::size_t k,
                            hipStream_t stream = nullptr);

/// Directly computes Y[B, M] = X_bf16[B, K] * W_quant[M, K]^T without
/// quantizing the activation. The Q8_0 small-batch route shares each weight
/// load across up to eight verification rows.
void LaunchBatchedQuantGEMMBf16(core::GgmlType type, const void* w,
                                const void* bf16_x, float* y, std::size_t batch,
                                std::size_t m, std::size_t k,
                                hipStream_t stream = nullptr);

/// Directly computes Y[B, M] = X_fp32[B, K] * W_quant[M, K]^T using the same
/// quant-block dot product and FP32 activation precision as decode. Intended
/// for short verification batches where exact target-path numerics matter.
/// Groups of up to sixteen rows share weight loads while preserving the
/// isolated production GEMV arithmetic order.
void LaunchBatchedQuantGEMMFp32(core::GgmlType type, const void* w,
                                const float* fp32_x, float* y,
                                std::size_t batch, std::size_t m, std::size_t k,
                                hipStream_t stream = nullptr);

/// An output head's rows for the two-stage head (split_head.hpp), when the
/// head is LaunchGEMV for one input, LaunchBatchedQuantGEMMFp32 for more, and
/// nothing follows it. Null for a format without row code.
std::unique_ptr<split_head::Rows> GemvSplitHeadRows(const void* weights,
                                                    core::GgmlType type,
                                                    std::size_t rows,
                                                    std::size_t width);

/// Q8_0 up projection with the SiLU multiply folded into its epilogue:
/// y[b, m] = silu(gate[b, m]) * (X[b, K] * W[M, K]^T), gate holding the
/// gate projection's output (y may alias gate). Uses the generic
/// small-batch geometry of LaunchBatchedQuantGEMMFp32, so each product
/// is bit-identical to the separate up launch; the caller keeps shapes
/// that take a specialized geometry in that launcher on the old route.
void LaunchBatchedQ8UpSiluFp32(const void* w, const float* fp32_x,
                               const float* gate, float* y, std::size_t batch,
                               std::size_t m, std::size_t k,
                               hipStream_t stream = nullptr);

/// One launch for two or three Q8_0 projections that share one FP32
/// activation: Y0[B, M0] = X[B, K] * W0^T, Y1[B, M1] = X * W1^T and, when
/// m2 != 0, Y2[B, M2] = X * W2^T. Same per-row arithmetic as the Q8_0
/// small-batch route above at two rows per wave; every output row is
/// bit-identical to the projections' separate launches. Returns false
/// (nothing launched) unless batch is 2..4, k <= 4096 and every m <= 4096.
bool TryLaunchFlintVerifyQ8Group(const void* w0, float* y0, std::size_t m0,
                                 const void* w1, float* y1, std::size_t m1,
                                 const void* w2, float* y2, std::size_t m2,
                                 const float* x, std::size_t batch,
                                 std::size_t k, hipStream_t stream);

/// The Q8_0 projection Y[rows, m] = X[rows, k] * W^T of a reply step's rows and
/// what follows it in one launch: hidden += Y, normed = rmsnorm(hidden) *
/// norm_weight and the Q8_1 copy (qs, ds) of normed, for every row. Bit-equal
/// to the separate launches. Returns false (nothing launched) unless rows is
/// 2..4, m and k are multiples of 32 and at most 4096.
bool TryLaunchQ8RowsAddNormQ8(const void* w, const float* x, float* y,
                              std::size_t rows, std::size_t m, std::size_t k,
                              float* hidden, const float* norm_weight,
                              float* normed, float eps, std::int8_t* qs,
                              float* ds, hipStream_t stream = nullptr);

// Strided Q8_0 batch GEMV, no staging launch.
void LaunchBatchedQuantGEMMFp32Strided(const void* w, const float* x,
                                       std::size_t x_stride, float* y,
                                       std::size_t y_stride, std::size_t batch,
                                       std::size_t m, std::size_t k,
                                       hipStream_t stream = nullptr);

/// Quantizes BF16 activation tensor X[B, K] to block_q8_1 activation blocks
void LaunchQuantizeActivationQ8_1(const void* bf16_x, void* q8_1_out,
                                  std::size_t batch, std::size_t k,
                                  hipStream_t stream = nullptr);

/// Quantizes FP32 activation tensor X[B, K] to block_q8_1 activation blocks
/// True when the fused SSM post-norm/gate + Q8_1 quantize kernel can take this
/// head shape.
[[nodiscard]] bool IsFusedSSMEpilogueQuantizeQ8_1Supported(
    std::uint32_t val_dim, std::size_t inner_size) noexcept;

/// SSM per-head post-RMSNorm + SiLU gate writing the tiled Q8_1 activation
/// directly (opt-c174-ssm-epilogue-quant). Use when `ssm_out` is Q8_0, so the
/// FP32 gated row has no other consumer. Bit-identical to
/// BatchedSSMPostNormGateKernel followed by an FP32 quantize.
void LaunchBatchedFusedSSMPostNormGateQuantizeQ8_1(
    const float* raw_out, const float* ssm_norm, const float* gate,
    void* q8_1_out, std::size_t batch_size, std::size_t inner_size,
    std::uint32_t num_heads, std::uint32_t val_dim,
    hipStream_t stream = nullptr);

/// True when the fused RMSNorm + Q8_1 quantize kernel can take this row length.
[[nodiscard]] bool IsFusedRMSNormQuantizeQ8_1Supported(
    std::size_t dim) noexcept;

/// Optional residual add + RMSNorm + tiled Q8_1 quantize in one pass
/// (opt-c173-norm-quant). Use when every projection reading the norm is Q8_0,
/// so neither the FP32 normed row nor the BF16 staging copy is needed. With
/// `residual` non-null the sum `x + residual` is normalized and also written to
/// `sum_out` for the next residual link. The normed values are bit-identical to
/// LaunchBatchedResidualAdd followed by LaunchBatchedRMSNorm.
void LaunchBatchedFusedRMSNormQuantizeQ8_1(
    const float* x, const float* residual, const float* weight, float* sum_out,
    void* q8_1_out, std::size_t batch_size, std::size_t dim, float eps,
    hipStream_t stream = nullptr);

void LaunchQuantizeActivationQ8_1FromFp32(const float* fp32_x, void* q8_1_out,
                                          std::size_t batch, std::size_t k,
                                          hipStream_t stream = nullptr);

/// Byte size of the tiled Q8_1 activation buffer a [batch, k] activation needs
/// before LaunchBatchedQuantGEMMPreQuantized can consume it.
[[nodiscard]] std::size_t QuantizedActivationBytes(std::size_t batch,
                                                   std::size_t k);

/// Fuses SwiGLU activation (SiLU(gate) * up) with Q8_1 quantization into one
/// kernel
void LaunchBatchedFusedSwiGLUQuantizeQ8_1(const float* gate, const float* up,
                                          void* q8_1_out, std::size_t batch,
                                          std::size_t k,
                                          hipStream_t stream = nullptr);

/// Directly computes Y[B, M] = X_q8_1[B, K] * W_q8_0[M, K]^T using LDS-staged
/// Matrix Core (WMMA) operations with pre-quantized activation blocks.
void LaunchBatchedQuantGEMMPreQuantized(core::GgmlType type, const void* w,
                                        const void* q8_1_x, float* y,
                                        std::size_t batch, std::size_t m,
                                        std::size_t k,
                                        hipStream_t stream = nullptr);

/// Directly computes dual GEMM:
///   Y_gate[B, M] = X_q8_1[B, K] * W_gate[M, K]^T
///   Y_up[B, M]   = X_q8_1[B, K] * W_up[M, K]^T
/// in a single fused kernel pass sharing activation memory reads and registers.
void LaunchBatchedDualQuantGEMMPreQuantized(
    core::GgmlType type, const void* w_gate, const void* w_up,
    const void* q8_1_x, float* y_gate, float* y_up, std::size_t batch,
    std::size_t m, std::size_t k, hipStream_t stream = nullptr);

/// True when LaunchBatchedDualQuantGEMMSwiGLUQuantizeQ8_1 can replace the
/// gate/up GEMM pair plus the separate SwiGLU-quantize pass
/// (opt-c192-swiglu-epilogue). `q8_out_bytes` is the capacity of the buffer the
/// fused epilogue will write the [batch, m] Q8_1 activation into; a caller that
/// reuses a differently shaped scratch has to pass its real size.
[[nodiscard]] bool IsFusedSwiGluGemmEpilogueSupported(
    core::GgmlType type, std::size_t batch, std::size_t m,
    std::size_t q8_out_bytes) noexcept;

/// Computes Y_gate[B, M] = X_q8_1[B, K] * W_gate[M, K]^T and then, in the up
/// projection's own epilogue, the tiled Q8_1 encoding of
/// SiLU(Y_gate) * (X_q8_1 * W_up^T) -- so the FP32 [B, M] up intermediate is
/// never stored and never read back. Bit-identical to the pair of GEMMs
/// followed by LaunchBatchedFusedSwiGLUQuantizeQ8_1. `q8_1_out` must not alias
/// `q8_1_x`.
void LaunchBatchedDualQuantGEMMSwiGLUQuantizeQ8_1(
    core::GgmlType type, const void* w_gate, const void* w_up,
    const void* q8_1_x, float* y_gate, void* q8_1_out, std::size_t batch,
    std::size_t m, std::size_t k, hipStream_t stream = nullptr);

/// Batched GEMM: Y[B, M] = X[B, K] * A[M, K]^T
void LaunchBatchedGEMM(const void* A, bool is_bf16, const float* X, float* Y,
                       std::size_t batch_size, std::size_t M, std::size_t K,
                       hipStream_t stream = nullptr);

/// Exact BF16-weight GEMM with FP32 activations, grouped into at most sixteen
/// rows. The per-output accumulation order matches the decode GEMV and does
/// not depend on the batch width.
void LaunchExactBf16GEMMFp32SmallBatch(const void* A, const float* X, float* Y,
                                       std::size_t batch_size, std::size_t M,
                                       std::size_t K,
                                       hipStream_t stream = nullptr);

/// Converts float buffer to bfloat16 buffer on GPU
void LaunchFloatToBfloat16(const float* in, void* out, std::size_t num_elements,
                           hipStream_t stream = nullptr);

/// Hardware-accelerated Batched GEMM: Y[B, M] = X[B, K] * A[M, K]^T using
/// hipBLAS
void LaunchHipblasGEMM(hipblasHandle_t handle, const void* A, bool is_bf16,
                       const float* X, float* Y, std::size_t batch_size,
                       std::size_t M, std::size_t K, void* d_x_bf16_buf,
                       hipStream_t stream = nullptr);

/// Direct BF16 GEMM without input conversion: Y[B, M] = X_bf16[B, K] *
/// A_bf16[M, K]^T
void LaunchHipblasGEMMBF16(hipblasHandle_t handle, const void* A_bf16,
                           const void* d_x_bf16, float* Y,
                           std::size_t batch_size, std::size_t M, std::size_t K,
                           hipStream_t stream = nullptr);

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_QWEN_HIP_OPS_GEMM_HPP_
