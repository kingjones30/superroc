#ifndef SUPERROC_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_BLASLT_HPP_
#define SUPERROC_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_BLASLT_HPP_

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>

namespace superroc::models::qwen38_flash_next::rocm {

/// Dense 16-bit projections with F32 accumulation and output. Plans depend
/// only on tensor geometry and the pinned HIP library, never runtime timing.
class BlasLt {
public:
  ~BlasLt();
  BlasLt(const BlasLt&) = delete;
  BlasLt& operator=(const BlasLt&) = delete;

  [[nodiscard]] static std::unique_ptr<BlasLt> Create(hipStream_t stream,
                                                      std::string* error_msg);

  /// Prepare descriptors and load the solution library without launching a
  /// GEMM or reading model data. Gemm uses the same exact-shape plan.
  [[nodiscard]] bool Prepare(hipDataType type, int m, int n, int k,
                             std::string* error_msg);
  /// Row-major out[n][m] = input[n][k] * weights[m][k]^T.
  /// Input rows are input_pitch elements apart (0: k). Only the shapes of
  /// TakesPitch accept padded rows.
  /// `position` is the first row's place in its text. With it, Flash-Next's own
  /// BF16 projections give a row the same bits in every pass that reads it:
  /// those of a pass from the start of the text. Without it (-1) they are the
  /// library's, which depend on the row's place in the pass.
  [[nodiscard]] bool Gemm(const void* weights, const void* input, float* out,
                          hipDataType type, int m, int n, int k,
                          std::string* error_msg, int input_pitch = 0,
                          std::int64_t position = -1);
  [[nodiscard]] static bool TakesPitch(hipDataType type, int m, int k);
  /// Gemm through the library kernel even where DenseBf16Gemm reproduces it
  /// (tests compare the two).
  [[nodiscard]] bool LibraryGemm(const void* weights, const void* input,
                                 float* out, hipDataType type, int m, int n,
                                 int k, std::string* error_msg);
  /// Whether Gemm runs DenseBf16Gemm for this shape (tests).
  [[nodiscard]] bool UsesOwnKernel(hipDataType type, int m, int n, int k,
                                   std::string* error_msg);

private:
  BlasLt() = default;

  struct Plan;
  std::unique_ptr<Plan> MakePlan(hipDataType type, int m, int n, int k,
                                 std::string* error_msg) const;
  Plan* FindPlan(hipDataType type, int m, int n, int k, std::string* error_msg);
  bool Run(Plan& plan, const void* weights, const void* input, float* out,
           std::string* error_msg);

  hipblasLtHandle_t handle_{nullptr};
  hipStream_t stream_{nullptr};
  std::map<std::array<int, 4>, std::unique_ptr<Plan>> plans_;
};

}  // namespace superroc::models::qwen38_flash_next::rocm

#endif  // SUPERROC_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_BLASLT_HPP_
