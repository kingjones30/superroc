#ifndef SUPERROC_MODELS_QWEN_MOE_QWEN_MOE_PREFILL_HPP_
#define SUPERROC_MODELS_QWEN_MOE_QWEN_MOE_PREFILL_HPP_

#include <hip/hip_runtime.h>

// KAT S6: expert-grouped MoE prefill.
//
// LaunchKatMoeRoutedGrouped routes a whole chunk (the caller already wrote
// token-major ids/weights), sorts (token, slot) pairs by expert on the device,
// and runs one W8A8 WMMA GEMM tile per expert group: gate, up, SwiGLU, down.
// The down projection scales by the router weight. The eight partials of a
// token are then summed in ascending slot order (the same order the m <= 4
// kernel accumulates), with no atomics.
//
// LaunchKatMoeSharedDense is one dense W8A8 GEMM over the chunk for the
// sigmoid-gated shared expert. y[t] is multiplied by sig[t] afterwards.
//
// Both reuse superroc_fp4's Ling3 grouped WMMA (SUPERROC_FP4_MOE_V2 selects
// BK). FP4 types 100/101 only. Returns SUPERROC_FP4_OK (0) or a
// SUPERROC_FP4_ERR_* code. A rejected launch does not write a silent zero.
//
// Scratch is process-global and sized for a 1024-token sub-batch (8192
// slots at top-8, the parallel grouper's cap). Calls are sequential on
// `stream`: each one drains `stream` before reusing the scratch.

int LaunchKatMoeRoutedGrouped(int qtype, const void* gate, const void* up,
                              const void* down, const float* x, const int* ids,
                              const float* weights, int n_tokens, int n_used,
                              int n_expert, int hidden, int n_ff, float* y,
                              hipStream_t stream);

int LaunchKatMoeSharedDense(int qtype, const void* gate, const void* up,
                            const void* down, const float* x, const float* sig,
                            int n_tokens, int hidden, int n_ff, float* y,
                            hipStream_t stream);

// MOEX: routed-expert prefill on the F16 matrix kernels.
//
// LaunchQwenMoeRoutedF16 routes a whole chunk, narrows the token rows to F16
// once, then runs the paired gate/up GEMM with SwiGLU (F16 out) and the down
// GEMM over those rows, all on F16 weights for the ROCmFP4 type 101 tensor
// encoding (the weights are decoded to F16 inside the kernel). A final kernel
// sums the token's `n_used` down rows weighted by the router weights, in
// float, slot ascending -- the same reduction LaunchKatMoeRoutedGrouped
// produces, so the caller's shared-expert add and combine are unchanged.
//
// The F16 stores are scaled down by 2^SUPERROC_MOE_F16_SHIFT (undone in the
// sum). Unless SUPERROC_MOE_F16_GUARD=0, a call whose sum is not finite (an
// F16 store overflowed) runs again at the next larger shift (4, 6, 8); a
// call that stays finite is unchanged bit for bit.
//
// Returns SUPERROC_FP4_OK when the launch completed, 1 when the call is not
// taken (nothing launched, or the guard still saw an overflow at shift 8: the
// caller then runs the grouped path, which writes y in full), and any other
// value is an error.
bool MoeF16ExpertsOn();

int LaunchQwenMoeRoutedF16(int qtype, const void* gate, const void* up,
                           const void* down, const float* x, const int* ids,
                           const float* weights, int n_tokens, int n_used,
                           int n_expert, int hidden, int n_ff, float* y,
                           hipStream_t stream);

#endif
