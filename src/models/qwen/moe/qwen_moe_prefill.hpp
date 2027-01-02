#ifndef SUPERROC_MODELS_QWEN_MOE_QWEN_MOE_PREFILL_HPP_
#define SUPERROC_MODELS_QWEN_MOE_QWEN_MOE_PREFILL_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"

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
// KatMoeGroupedScratchBytes is its size for passes of `n_tokens`,
// KatMoeGroupedScratchHeldBytes what it takes now.

/// Tokens one call takes at most. The last pass of a prompt is up to a quarter
/// longer than the others; arena.cpp checks that its rows fit here.
inline constexpr int kKatMoeMaxTokens = 5120;

std::size_t KatMoeGroupedScratchBytes(int n_tokens, int n_used, int n_expert,
                                      int hidden, int n_ff, int shared_ff);
std::size_t KatMoeGroupedScratchHeldBytes();

// Takes that memory before the first pass (a shared expert: n_used = 1 and
// n_expert = 1). False: not all of it fits; a pass asks again for the rest.
bool ReserveKatMoeGroupedScratch(int n_tokens, int n_used, int n_expert,
                                 int hidden, int n_ff);

// The error of a pass over experts that returned `rc`; it names missing memory.
inline std::runtime_error QwenMoePassError(const char* what, int rc) {
  return std::runtime_error(std::string(what) + (rc == SUPERROC_FP4_ERR_MEMORY
                                                     ? ": out of memory"
                                                     : ""));
}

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
// sum). Unless SUPERROC_MOE_F16_GUARD=0, tokens whose sum is not finite (an
// F16 store overflowed) are computed again at the next larger shift (4, 6,
// 8), and those that overflow there too take the grouped path. Every other
// token keeps the bytes it would have alone, whatever tokens share its pass.
//
// Returns SUPERROC_FP4_OK when y is written, 1 when the call is not taken
// (nothing launched: the caller then runs the grouped path), and any other
// value is an error.
bool MoeF16ExpertsOn();

/// The fewest rows of a pass that takes this route: 2, or up to 128 by
/// SUPERROC_MOE_F16_ROWS. A shorter pass runs the grouped experts, and the two
/// round differently.
int MoeF16MinRows();

// Device memory of that route for passes of `n_tokens`, and what it takes now.
// It stands beside the grouped route's scratch, which such a pass still
// allocates for the shared expert.
std::size_t QwenMoeRoutedF16ScratchBytes(int n_tokens, int n_used, int n_expert,
                                         int hidden, int n_ff);
std::size_t QwenMoeRoutedF16ScratchHeldBytes();

// Takes that memory before the first pass, so that a load can choose another
// route while it still can. False: it did not fit and nothing of it is held.
bool ReserveQwenMoeRoutedF16Scratch(int n_tokens, int n_used, int n_expert,
                                    int hidden, int n_ff);

// What a prompt pass does with that sum in a model with a shared expert and
// plain residuals, done by the summing kernel itself instead of four more
// passes over the rows: add the shared expert's rows, add the result to the
// residual rows (in place), and the RMS norm that reads them next, as F16.
// Every step rounds as its own kernel does, so the bytes are the same.
struct QwenMoeRowTail {
  const void* x_half = nullptr;      // the token rows as F16, or null
  const float* shared = nullptr;     // [n_tokens][hidden]; null with `y`: none
  float* hidden = nullptr;           // [n_tokens][hidden]
  const float* next_norm = nullptr;  // the norm's weight, null for no norm
  void* next_half = nullptr;         // its F16 rows; must not be x_half
  float eps = 0.0F;
  bool partial = false;  // out: only the overflowed tokens are left to do
};

// Whether that kernel takes rows of this width.
bool QwenMoeRowTailFits(std::size_t hidden);

// The same for rows that are ready in `y`: an attention output, or the sum of
// another route. After a `partial` tail: for the tokens that one left.
int LaunchQwenMoeRowTail(const float* y, const QwenMoeRowTail& tail,
                         int n_tokens, int hidden, hipStream_t stream);

// With `tail`, `x` is read only without tail->x_half, and nothing is written
// to `y`. A return value of 1 leaves the tail to the caller (`partial`).
int LaunchQwenMoeRoutedF16(int qtype, const void* gate, const void* up,
                           const void* down, const float* x, const int* ids,
                           const float* weights, int n_tokens, int n_used,
                           int n_expert, int hidden, int n_ff, float* y,
                           hipStream_t stream, QwenMoeRowTail* tail = nullptr);

// The rows whose F16 products overflow: a route of the caller's own, for the
// types superroc_fp4_moe_prefill_gelu does not take. It gets the gathered
// rows (float), the ids and the weights that go with them, and writes their
// y. SUPERROC_FP4_OK or an error.
using MoeMarkedRows = int (*)(int qtype, const void* gate_up, const void* down,
                              const float* x, const int* ids,
                              const float* weights, int rows, int n_used,
                              int n_expert, int hidden, int n_ff, float* y,
                              hipStream_t stream);

// The same route for experts whose gate and up rows stand behind each other in
// one tensor, gate_up [n_expert][2 * n_ff][hidden], with the tanh form of GELU
// on the gate instead of SiLU. `hidden` is a multiple of 256, any other is not
// taken. Every row count is, with the same bits for a row in a pass of any
// length. Tokens that overflow at every shift take
// superroc_fp4_moe_prefill_gelu, or `marked` when it is given.
int LaunchGeluMoeRoutedF16(int qtype, const void* gate_up, const void* down,
                           const float* x, const int* ids, const float* weights,
                           int n_tokens, int n_used, int n_expert, int hidden,
                           int n_ff, float* y, hipStream_t stream,
                           const __half* x_half = nullptr,
                           MoeMarkedRows marked = nullptr);

#endif
