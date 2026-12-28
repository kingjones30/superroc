#pragma once
// superroc_fp4_moe_prefill_situ.hpp — grouped prompt-pass MoE prefill for the
// Inkling MoE (merged gate_up + SITU expert FFN).
//
// expert_ffn_dev_batch_situ is a per-row GEMV: 2048 rows cost ~300 ms per layer
// pass, far too slow for prefill. This TU copies the grouped matrix-core
// pipeline of the KAT MoE prefill (src/models/qwen/moe/qwen_moe_prefill.hip,
// the routed function): superroc_fp4_moe_group_batch32k grouping,
// superroc_fp4_wmma_quant of the gathered rows,
// superroc_fp4_wmma_gemm_grp64_dev / _grp_bk_dev, an elementwise SITU, quantize
// h, the down GEMM with slot_w, the per-token combine. Differences from the KAT
// TU:
//
//   * merged gate_up = ONE grouped GEMM with n = 2*n_ff output rows and the
//     expert stride of 2*n_ff rows, then a SITU kernel that reads
//     gate = row j and up = row n_ff + j of each slot's output;
//   * the SITU epilogue h = beta*tanh(g/beta)*sigmoid(g) *
//     (lb > 0 ? lb*tanh(u/lb) : u), the same formula as
//     superroc_fp4_situ_elem in superroc_fp4_gemv_q8.hip;
//   * the combine (superroc_fp4_slot_gather_sum) adds the slots in ascending
//     slot order: deterministic, no atomics.
//
// Types 100/101 and Q8_0 (type 8, the Inkling layers 20-23 experts and the
// Q8_0 file). Returns SUPERROC_FP4_OK (0) or a SUPERROC_FP4_ERR_*
// code. Scratch is process-global to this TU and sized for n_tokens <= 4096 at
// top-8 (32768 slots, the 32k grouper's cap). Calls are sequential on `stream`.

#include <hip/hip_runtime.h>

/// The most rows one call takes; a caller with a wider pass splits it.
inline constexpr int kFp4MoePrefillMaxTokens = 4096;

int superroc_fp4_moe_prefill_situ(int qtype, const void* gate_up,
                                  const void* down, const float* x,
                                  const int* ids_d, const float* w_d,
                                  int n_tokens, int n_used, int n_expert, int k,
                                  int n_ff, float beta, float lb, float* y,
                                  hipStream_t stream);

// optional gate/up hook. When non-null, RoutedCall runs gate_up_fn on the
// null stream INSTEAD OF wmma_quant(x) + RunGemm("gate"); everything else
// (grouping, SITU, quant h, down, gather) is unchanged. gate_up_fn writes
// gu_pos[p * m2 + c] (m2 = 2 * n_ff) for every live group position p.
typedef int (*SuperrocFp4GateUpFn)(void* ctx, const float* x, const int* ids,
                                   const int* token_slots, int n_tokens,
                                   int n_used, int n_expert, int k, int m2,
                                   float* gu_pos);

// optional down hook. When non-null, RoutedCall runs down_fn on the null
// stream INSTEAD OF wmma_quant(hs) + RunGemm("down") +
// superroc_fp4_slot_gather_sum. hs and slot_w are POSITION-ordered; down_fn
// writes y[t * k + c] for every token. down_pos is scratch the caller lends
// for [slots * k] floats of position-ordered down partials.
typedef int (*SuperrocFp4DownFn)(void* ctx, const float* hs,
                                 const float* slot_w, const int* token_slots,
                                 int n_tokens, int n_used, int n_expert,
                                 int n_ff, int k, float* down_pos, float* y);

int superroc_fp4_moe_prefill_situ_ex(
    int qtype, const void* gate_up, const void* down, const float* x,
    const int* ids_d, const float* w_d, int n_tokens, int n_used, int n_expert,
    int k, int n_ff, float beta, float lb, float* y, hipStream_t stream,
    SuperrocFp4GateUpFn gate_up_fn, void* gate_up_ctx,
    SuperrocFp4DownFn down_fn, void* down_ctx);

// gemma4: the same grouped pipeline with the GELU-tanh epilogue
// h = 0.5*g*(1 + tanh(0.7978845608*g*(1 + 0.044715*g*g))) * u (f32) in place
// of SITU. Same shape rules, scratch and return codes; no hooks.
int superroc_fp4_moe_prefill_gelu(int qtype, const void* gate_up,
                                  const void* down, const float* x,
                                  const int* ids_d, const float* w_d,
                                  int n_tokens, int n_used, int n_expert, int k,
                                  int n_ff, float* y, hipStream_t stream);

// Weighted slot gather: y[t * k + c] = sum over s of
// slot_w[token_slots[t * n_used + s]] * partials[pos * k + c]. One block per
// token, 256 threads; the s loop ascends, the same order as
// superroc_fp4_slot_gather_sum, so the result is bit-identical to a CPU
// loop in that order.
int superroc_fp4_slot_gather_wsum(const float* partials, const float* slot_w,
                                  const int* slot, float* y, int n_used, int k,
                                  int n_tokens);

// Prompt-pass expert measurement. All zero unless SUPERROC_INK_EXPERT_PROFILE=1
// was set for the calls since the last reset. Group buckets are the grouper's
// grp_cnt (cap 256), summed over those calls. waste64 / waste16 are the padded
// tokens a single 64-token or 16-token tile would leave empty.
struct SuperrocFp4ExpertProf {
  int calls = 0;
  double gateup_ms = 0.0;
  double down_ms = 0.0;
  int grp_1_16 = 0;
  int grp_17_32 = 0;
  int grp_33_48 = 0;
  int grp_49_64 = 0;
  int grp_65_128 = 0;
  int grp_129_256 = 0;
  long long tok_1_16 = 0;
  long long tok_17_32 = 0;
  long long tok_33_48 = 0;
  long long tok_49_64 = 0;
  long long tok_65_128 = 0;
  long long tok_129_256 = 0;
  long long waste64 = 0;
  long long waste16 = 0;
};

void superroc_fp4_expert_prof_reset();
SuperrocFp4ExpertProf superroc_fp4_expert_prof_get();
