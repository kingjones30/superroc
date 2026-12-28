#ifndef SUPERROC_MODELS_QWEN_HIP_OPS_PREFILL_FP16_HPP_
#define SUPERROC_MODELS_QWEN_HIP_OPS_PREFILL_FP16_HPP_
#include <cstddef>
#include <vector>

#include "src/core/gguf_reader.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
namespace superroc::hip {
enum class ShortRowsEpilogue { Store, SwiGLU, Residual, Pair };
struct ShortRowsEntry {
  unsigned m, k;
  ShortRowsEpilogue epi;
  core::GgmlType type;
  unsigned from, to;
};
std::vector<ShortRowsEntry> QwenShortRowsRules();
bool RunShortRowsCheck(const ShortRowsEntry& rule, const void* w,
                       const void* up, const void* x, float* y, float* scratch,
                       std::size_t batch, bool reference, hipStream_t stream);

// The half buffers contain IEEE FP16, not BF16. Callers reuse the existing
// scratch allocations after their BF16 contents are no longer live.
void LaunchFloatToFp16(const float* input, void* output, std::size_t elements,
                       hipStream_t stream);
// Optional residual and sum_out preserve the FP32 residual link; sum_out may
// alias input. The normalization reduction matches LaunchBatchedRMSNorm.
// The FP16 output must be disjoint from the FP32 inputs and weights.
void LaunchBatchedRMSNormFp16(const float* input, const float* residual,
                              const float* weight, float* sum_out, void* output,
                              std::size_t batch, std::size_t dim, float eps,
                              hipStream_t stream);
// Packed GGUF weights are scaled in FP32, rounded to FP16 inside the kernel,
// then multiplied by FP16 activations with FP32 accumulation in K16 order.
// Supports the Qwen27B Q4 shard's native quant formats and K divisible by 256.
void LaunchBatchedQuantGEMMFp16(core::GgmlType type, const void* weights,
                                const void* input, float* output,
                                std::size_t batch, std::size_t m, std::size_t k,
                                hipStream_t stream);
// Same products, stored as halves: accumulation stays FP32 and only the
// final store rounds to FP16 (half the bytes of the FP32 form above).
void LaunchBatchedQuantGEMMFp16Half(core::GgmlType type, const void* weights,
                                    const void* input, __half* output,
                                    std::size_t batch, std::size_t m,
                                    std::size_t k, hipStream_t stream);
// Fuses the up projection and SwiGLU. gate is FP32; output is FP16 and must
// not alias input. Its storage may reuse the otherwise dead FP32 up buffer.
void LaunchBatchedQuantGEMMSwiGLUFp16(core::GgmlType type, const void* weights,
                                      const void* input, const float* gate,
                                      void* output, std::size_t batch,
                                      std::size_t m, std::size_t k,
                                      hipStream_t stream);
// Adds the completed FP32 dot product to residual in place. Input and residual
// must not alias; accumulation starts at zero, as in the standalone GEMM.
void LaunchBatchedQuantGEMMResidualFp16(core::GgmlType type,
                                        const void* weights, const void* input,
                                        float* residual, std::size_t batch,
                                        std::size_t m, std::size_t k,
                                        hipStream_t stream);
// Qualified gate/up weight pairs share a kernel that emits FP16 SwiGLU
// directly. Returns false without launching for other pairs.
// All buffers are disjoint; the output may reuse the dead FP32 up allocation.
bool TryLaunchShortRowsPair(core::GgmlType gate_type, core::GgmlType up_type,
                            const void* w, const void* up, const void* x,
                            void* y, float* scratch, std::size_t batch,
                            std::size_t m, std::size_t k, hipStream_t stream);
// Optional: computes only output columns [0, cols_limit) (a multiple of 128,
// at most m); the rest of y is not written. 0 = all columns.
bool TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
    core::GgmlType gate_type, core::GgmlType up_type, const void* gate_weights,
    const void* up_weights, const void* input, void* output, std::size_t batch,
    std::size_t m, std::size_t k, hipStream_t stream,
    std::size_t cols_limit = 0);
// NemoChonk's dense 4-bit projections as unpacked FP16 panels (two bytes per
// weight, 256-row packs). PackDensePanel needs rows % 256 == 0 and
// cols % 64 == 0. DensePanelGemm multiplies any number of prompt rows and gives
// the same bytes as LaunchBatchedQuantGEMMFp16 on the packed weight. The padded
// form (a scratch buffer of batch * (cols + 64) halves) takes multiples of 256
// rows only. Both return false when they do not launch.
// With `relu_limit` > 0 (panels only) `output` receives batch * rows HALVES of
// c * c, c = max(0, relu_limit * tanh(v / relu_limit)): the feed-forward
// activation in the store step, same bits as a pass of its own over the floats.
// PackHalfPanel makes the same panel from rows of halves.
// With `first_rows` > 0 (a multiple of 256, panels only) only the first that
// many of the `rows` outputs of each input row are computed and written, at the
// places the whole product gives them.
bool PackDensePanel(const void* weights, void* panel, unsigned rows,
                    unsigned cols);
bool PackHalfPanel(const void* weights, void* panel, unsigned rows,
                   unsigned cols);
bool DensePanelGemm(const void* weights, const void* input, float* output,
                    unsigned batch, unsigned rows, unsigned cols, void* padded,
                    bool panel, float relu_limit = 0.0F,
                    unsigned first_rows = 0);
// Same panel products, stored as halves (FP32 accumulation, final store
// rounds to FP16). No activation limit: the plain store only.
bool DensePanelGemmHalf(const void* weights, const void* input, __half* output,
                        unsigned batch, unsigned rows, unsigned cols,
                        void* padded, bool panel, unsigned first_rows = 0);
}  // namespace superroc::hip
#endif
#endif
