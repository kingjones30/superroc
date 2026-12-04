#pragma once
// Routed-expert FFN for small verify batches (1..3 rows), FP4 experts.
//
// Same values, byte for byte, as superroc_fp4_expert_ffn_grouped on its
// slot-walk route (fewer than SUPERROC_MOE_ONCE_MIN_ROWS rows), in two
// launches instead of three:
//   1. gate + up + SwiGLU, one wave per row, with the Q8_1 quantisation of
//      the SwiGLU output folded in (a CTA owns one 32-value block);
//   2. down + the weighted slot sum. When an expert row is 16 blocks or
//      fewer (Qwen4: 512 = 16 x 32) one wave serves two slots at once, one
//      per 16-lane half, so no lane idles and the slot chain is half as long.
// The per-row block order, the reduction tree, SwiGLU, the quantisation and
// the `acc += weight * part` order are those of the separate kernels; the
// unit test compares the outputs bit for bit.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

extern "C" {

/// x quantised to Q8_1 already (xq[n_tokens*k], xd[n_tokens*k/32]). ids /
/// weights are device, flat s = token * n_used + slot. hq / hd are scratch
/// for n_tokens * n_used * n_ff values. Invalid expert ids set *rc to 1
/// (device-visible memory, read by the caller after its sync). gu_rows is
/// the rows each wave of the gate/up kernel walks side by side (1, 2 or 4).
/// Returns 0, or 1 when the shape or type is not served here (nothing queued).
int superroc_xpert_moe_ffn(int qtype, const void* gate, const void* up,
                           const void* down, const int8_t* xq, const float* xd,
                           const int* ids_d, const float* weights_d,
                           int n_tokens, int n_used, int n_expert, int k,
                           int n_ff, float limit, float* y, int8_t* hq,
                           float* hd, int* rc, int group, int gu_rows,
                           hipStream_t stream);

/// Whether superroc_xpert_moe_ffn serves this shape (no launch).
int superroc_xpert_moe_supported(int qtype, int n_tokens, int n_used, int k,
                                 int n_ff, int group);

}  // extern "C"
