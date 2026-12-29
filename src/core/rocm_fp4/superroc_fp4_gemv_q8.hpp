#pragma once
// Dropped-stream fixes -- see superroc_fp4_moe.hpp.
#include <hip/hip_runtime.h>
#include <stdint.h>

// Slot-set ownership. Defined when this header declares the ownership
// API below (configure/attach/warm/check_set/peek_set); tests use it to
// compile their ownership checks only against a patched tree.
#define SUPERROC_FP4_SLOT_OWNER 1
// Activation-quantised ROCmFP4 GEMV.
//
// The decode step's matvecs are ~78 % of GPU time and move only ~54 GB/s of the
// box's ~256 GB/s, so the bottleneck is the per-element work:
// superroc_fp4_moe.hip's k_gemv_wide decodes every FP4 weight to float and
// multiplies. This is the fork's MMVQ arithmetic instead -- the ACTIVATION is
// quantised to Q8_1 (int8 + one scale per 32 values), and the row dot is an
// integer dot of the int8- expanded FP4 codes against it, with one scale
// multiply per 32 weights. That is what ggml's rocmfp4_vec_dot_q4_0_q8_1 does,
// so this also moves superroc's numerics toward the reference: llama.cpp
// quantises the activation for these tensors too.
//
// Defined in kernels/superroc_fp4_gemv_q8.hip; declared here so
// superroc_fp4_moe.hip can call it. Nothing in rocm_backend.cpp has to change:
// superroc_fp4_gemv() routes ROCmFP4 (types 100 and 101, which is every weight
// matrix in Ling-3.0-flash) here on its own.
//
// Q8_1 buffer contract (internal, not ggml's on-disk layout):
//   qs[0 .. k)          int8, element i at qs[i]
//   ds[0 .. k/32)       float, the scale of qs[32*b .. 32*b+32)
// The ROCmFP4 weight block is also 32 values, so weight block b pairs with
// ds[b].

#ifdef __cplusplus
extern "C" {
#endif

/// Slots for superroc_fp4_quant_q8(). Each is an independent pair of device
/// buffers. 0 is superroc_fp4_gemv_fp4()'s own scratch; 1 and 2 are the expert
/// FFN's input (shared by gate and up) and its SwiGLU output (input to down).
enum {
  SUPERROC_FP4_Q8_SLOT_GENERIC = 0,
  SUPERROC_FP4_Q8_SLOT_FFN_X = 1,
  SUPERROC_FP4_Q8_SLOT_FFN_H = 2,
  SUPERROC_FP4_Q8_SLOT_MOE_H = 3,
  // st->normed, quantised ONCE per layer and shared by that
  // layer's attention projections instead of being re-quantised by each of
  // them.
  SUPERROC_FP4_Q8_SLOT_ATTN_NORM = 4,
  // Slot count for WarmupRocmFp4Slots; keep in step
  // with the kernel enum in superroc_fp4_gemv_q8.hip.
  SUPERROC_FP4_Q8_SLOT_COUNT = SUPERROC_FP4_Q8_SLOT_ATTN_NORM + 1,
};

/// Quantise x[0..k) into a caller-chosen slot (k % 32 == 0).
///
/// This is the ONLY supported way to quantise once and reuse: the caller NAMES
/// the slot, so nothing can go stale. A pointer-keyed cache must never be used
/// here -- st->normed holds the NEXT layer's activation the moment rms_norm
/// returns, and a cache keyed on the pointer would silently hand back the
/// previous layer's vector.
int superroc_fp4_act_prepare(const float* x, int k, int slot,
                             hipStream_t stream = nullptr);

/// Quantise x[0..k) into a slot (k % 32 == 0). Returns SUPERROC_FP4_OK or
/// SUPERROC_FP4_ERR_ARG.
int superroc_fp4_quant_q8(const float* x, int k, int slot,
                          hipStream_t stream = nullptr);

/// Grow the FFN_X slot to k and return its qs/ds device pointers. No quant
/// kernel. k % 32 == 0. The caller writes Q8_1 with the same loop as
/// superroc_fp4_quant_q8, then calls superroc_fp4_expert_ffn_dev_situ_xq.
int superroc_fp4_ffn_x_map(int k, hipStream_t stream, int8_t** qs, float** ds);

/// Grow `slot` to k and return its qs/ds. No quant kernel. The caller writes
/// Q8_1 with the same loop as superroc_fp4_quant_q8. k % 32 == 0.
int superroc_fp4_slot_map(int slot, int k, hipStream_t stream, int8_t** qs,
                          float** ds);

/// Override from SUPERROC_FP4_MOE_WAVE: 0, 1, 2, or 3, for every tensor type.
/// Unset returns -1. The launch then uses mode 3 for type 100 and mode 0 for
/// type 101 and Q8.
int superroc_fp4_moe_wave_mode(void);

/// Matvec against the activation already quantised into `slot`.
int superroc_fp4_gemv_fp4_q8(int qtype, const void* W, int slot, float* y,
                             int k, int n, hipStream_t stream = nullptr);

/// One matrix in a superroc_fp4_gemv_fp4_q8_list launch. `slot` already holds
/// that matrix's Q8 activation. `n` is the row count. `k` is the list call's k.
struct superroc_fp4_gemv_list_item {
  int qtype;
  const void* w;
  int slot;
  float* y;
  int n;
};

/// y_i = W_i * act(slot_i) for 1..6 ROCmFP4 matrices, one launch. Grid is the
/// sum of each matrix's block count. Each row's math and order match
/// superroc_fp4_gemv_fp4_q8's CTA-64 / grid-stride kernel. Returns
/// SUPERROC_FP4_ERR_ARG (nothing queued) when the warp-per-row variant is on,
/// so the caller can launch the matrices one by one.
int superroc_fp4_gemv_fp4_q8_list(
    int count, const struct superroc_fp4_gemv_list_item* items, int k,
    hipStream_t stream = nullptr);

/// Memcmp the list launch against one superroc_fp4_gemv_fp4_q8 per matrix.
/// Prints one INKPROJ_L1 line. Returns 0 when every compared float matches.
int superroc_fp4_gemv_fp4_q8_list_check(void);

/// Matvec that quantises the activation itself.
int superroc_fp4_gemv_fp4(int qtype, const void* W, const float* x, float* y,
                          int k, int n, hipStream_t stream = nullptr);

/// Grouped, device-routed expert FFN for ONE token: reads the router's ids and
/// weights where superroc_fp4_route left them (both DEVICE pointers -- no D2H
/// copy, no host loop, and no sync), runs gate+up+SwiGLU in one launch,
/// quantises that for the down projection in a second, and does down plus the
/// weighted expert sum in a third, accumulating the n_used experts in a fixed
/// slot order. WRITES y (it does not accumulate into it). ROCmFP4 (100/101) and
/// a single token only; anything else returns SUPERROC_FP4_ERR_ARG so the
/// caller can fall back to superroc_fp4_expert_ffn.
int superroc_fp4_expert_ffn_dev(int qtype, const void* gate, const void* up,
                                const void* down, const float* x,
                                const int* ids_d, const float* weights_d,
                                int n_used, int n_expert, int k, int n_ff,
                                float limit, float* y,
                                hipStream_t stream = nullptr);

/// Super Roc QSM: superroc_fp4_expert_ffn_dev that does NOT quantise x: it
/// reuses the Q8 copy of x already in this stream's FFN_X slot. Valid only
/// right after a superroc_fp4_expert_ffn_dev on the SAME stream with the SAME x
/// and k (the shared expert after the routed experts of one token), with
/// nothing in between quantising into FFN_X. Results are bit-identical to
/// superroc_fp4_expert_ffn_dev; one quantise launch fewer.
int superroc_fp4_expert_ffn_dev_xq(int qtype, const void* gate, const void* up,
                                   const void* down, const float* x,
                                   const int* ids_d, const float* weights_d,
                                   int n_used, int n_expert, int k, int n_ff,
                                   float limit, float* y,
                                   hipStream_t stream = nullptr);

/// One Q8_0 matvec, y[0..m) = A[m][k] . x, to run inside another launch.
/// m even, k % 32 == 0.
struct superroc_fp4_q8_0_side {
  const void* a;
  const float* x;
  float* y;
  int m;
  int k;
  /// Optional (hidden != null, m == the experts' k): the launch also ends the
  /// layer, see superroc_fp4_layer_end; *side_done is then 2.
  float* hidden{nullptr};
  const float* norm_weight{nullptr};
  float* normed{nullptr};
  float eps{0.0F};
};

/// What ends a mixture layer: the shared expert's Q8_0 down projection
/// shared_y = A[k][shared_k] . shared_x, then hidden += routed + shared_y and
/// normed = rmsnorm(hidden) * norm_weight, for every row. Rows lie k (and
/// shared_k) values apart.
struct superroc_fp4_layer_end {
  const void* shared_down;
  const float* shared_x;
  float* shared_y;
  int shared_k;
  float* hidden;
  const float* norm_weight;
  float* normed;
  float eps;
};

/// superroc_fp4_expert_ffn_dev_xq that also runs `side` in the grid of its
/// down launch (blocks after the down blocks, one row pair per wave, the same
/// arithmetic as the Q8_0 block GEMV). *side_done is 1 when the side ran; on
/// any other down path (or a side that is not m even / k % 32) it is 0 and
/// nothing of the side was queued, so the caller runs it. side may be null.
/// fold_hq != 0 quantises the gate/up output for the down projection inside
/// the gate/up launch (the CTA that completes a 32-value group quantises it
/// with the quant kernel's body), one launch fewer. The expert output is
/// bit-identical to superroc_fp4_expert_ffn_dev_xq.
int superroc_fp4_expert_ffn_dev_xq_side(
    int qtype, const void* gate, const void* up, const void* down,
    const float* x, const int* ids_d, const float* weights_d, int n_used,
    int n_expert, int k, int n_ff, float limit, float* y,
    const struct superroc_fp4_q8_0_side* side, int* side_done, int fold_hq,
    hipStream_t stream = nullptr);

/// moebatch: the same FFN over `rows` rows of one layer in one launch per stage
/// (gate/up+SwiGLU, then the weighted down projection). Bit-identical to
/// calling superroc_fp4_expert_ffn_dev once per row. quantize_x == 0 reuses the
/// FFN_X slot exactly as the _xq entry point does. Refused with
/// SUPERROC_FP4_ERR_ARG when the geometry is not covered, so the caller can
/// fall back to a per-row loop; a refusal has queued nothing that is read.
int superroc_fp4_expert_ffn_dev_batch(
    int qtype, const void* gate, const void* up, const void* down,
    const float* x, const int* ids_d, const float* weights_d, int rows,
    int n_used, int n_expert, int k, int n_ff, float limit, float* y,
    hipStream_t stream = nullptr, int quantize_x = 1);

/// The Q8_1 copy of `rows` expert input rows of k values that
/// superroc_fp4_expert_ffn_rows_end reads: the caller writes it with the loop
/// of superroc_fp4_quant_q8 before that call. Grows on demand.
int superroc_fp4_rows_x_map(int rows, int k, int8_t** qs, float** ds,
                            hipStream_t stream = nullptr);

/// superroc_fp4_expert_ffn_dev_batch and the end of the layer in two launches:
/// gate, up, SwiGLU and its Q8_1 copy, then the down projections, the residual
/// add and the next norm. Bit-identical to the separate launches of every row.
/// Refused with SUPERROC_FP4_ERR_ARG (nothing queued) unless rows is 2..4,
/// n_ff is 512 and the types are ROCmFP4 with a Q8_0 shared matrix.
int superroc_fp4_expert_ffn_rows_end(int qtype, const void* gate,
                                     const void* up, const void* down,
                                     const int* ids_d, const float* weights_d,
                                     int rows, int n_used, int n_expert, int k,
                                     int n_ff, float limit, float* y,
                                     const struct superroc_fp4_layer_end* end,
                                     hipStream_t stream = nullptr);

/// What the launches around a verify round of experts already did or will do.
struct superroc_fp4_moe_round {
  /// In: the Q8_1 rows of x when an earlier launch wrote them, else null.
  const int8_t* xq{nullptr};
  const float* xd{nullptr};
  /// In: leave the weighted sum over the slots to the caller where the slots
  /// have outputs of their own.
  bool keep_parts{false};
  /// Out: those outputs, k values each: slot s of row r at r * n_used + s, the
  /// shared expert of row r at rows * n_used + r. Null: `out` holds the sum.
  const float* parts{nullptr};
};

/// moefuse: the routed experts and the shared expert of a verify round in one
/// launch per stage, the shared combine folded into the down launch. 2 to 32
/// rows: up to 8 from one request, more when several requests share a round
/// (n_expert <= 256 then); each distinct expert is read once per four users.
/// Refused with SUPERROC_FP4_ERR_ARG so the caller falls back to its per-row
/// loop when the geometry is not covered.
int superroc_fp4_expert_ffn_dev_batch_all(
    int qtype, const void* gate, const void* up, const void* down,
    const void* gate_s, const void* up_s, const void* down_s, const float* x,
    const int* ids_d, const float* weights_d, const float* sig_d, int rows,
    int n_used, int n_expert, int k, int n_ff, int n_ff_s, float limit,
    float* out, hipStream_t stream = nullptr,
    struct superroc_fp4_moe_round* round = nullptr);

/// Merged gate_up + SITU expert FFN for ONE token (Inkling MoE): `gate_up`
/// holds 2*n_ff rows per expert (gate rows 0..n_ff-1, up rows n_ff..2*n_ff-1 of
/// each expert), h = beta*tanh(g/beta)*sigmoid(g) * (lb > 0 ? lb*tanh(u/lb) :
/// u), y = sum over the n_used slots of weights_s * down_e(h_s). Same slots,
/// quantisation and down path as superroc_fp4_expert_ffn_dev; WRITES y.
/// Types 100/101 and Q8_0 (type 8); the swiglu entries stay 100/101 only.
int superroc_fp4_expert_ffn_dev_situ(int qtype, const void* gate_up,
                                     const void* down, const float* x,
                                     const int* ids_d, const float* weights_d,
                                     int n_used, int n_expert, int k, int n_ff,
                                     float beta, float lb, float* y,
                                     hipStream_t stream = nullptr);

/// situ that does not quantise x. FFN_X on this stream must already hold the
/// Q8_1 of x (see superroc_fp4_ffn_x_map). Same kernels after that point.
int superroc_fp4_expert_ffn_dev_situ_xq(
    int qtype, const void* gate_up, const void* down, const float* x,
    const int* ids_d, const float* weights_d, int n_used, int n_expert, int k,
    int n_ff, float beta, float lb, float* y, hipStream_t stream = nullptr);

/// gemma4 expert FFN for ONE token: merged gate_up as in
/// superroc_fp4_expert_ffn_dev_situ, h = gelu_tanh(g) * u in f32 (0.5*g*(1 +
/// tanh(0.7978845608*g*(1 + 0.044715*g*g))) * u), y = sum over the n_used
/// slots in slot order of weights_s * down_e(h_s). Types 100, 101 and Q8_0;
/// WRITES y. One warp per (slot, row) gate/up kernel, then the same Q8_1 h
/// slot and weighted-rows down kernel as the other entries.
int superroc_fp4_expert_ffn_dev_gelu(int qtype, const void* gate_up,
                                     const void* down, const float* x,
                                     const int* ids_d, const float* weights_d,
                                     int n_used, int n_expert, int k, int n_ff,
                                     float* y, hipStream_t stream = nullptr);

/// The same with separate gate and up tensors of n_ff rows per expert
/// (gemma4's dense feed-forward: n_used = n_expert = 1, id 0, weight 1.0).
int superroc_fp4_expert_ffn_dev_gelu_split(
    int qtype, const void* gate, const void* up, const void* down,
    const float* x, const int* ids_d, const float* weights_d, int n_used,
    int n_expert, int k, int n_ff, float* y, hipStream_t stream = nullptr);

// Arm per-kernel hipEvents around the single-token expert FFN. Flush prints
// INK_EXPERT_SPLIT after the profiled step's stream has been synchronized.
// No-ops unless SUPERROC_INK_EXPERT_SPLIT=1.
void superroc_fp4_expert_split_arm(int on);
void superroc_fp4_expert_split_flush(void);

/// moebatch SITU: the same FFN over `rows` rows in one launch per stage.
/// Bit-identical to calling superroc_fp4_expert_ffn_dev_situ once per row.
int superroc_fp4_expert_ffn_dev_batch_situ(
    int qtype, const void* gate_up, const void* down, const float* x,
    const int* ids_d, const float* weights_d, int rows, int n_used,
    int n_expert, int k, int n_ff, float beta, float lb, float* y,
    hipStream_t stream = nullptr, int quantize_x = 1);

/// Union SITU: the same FFN over `rows` (1..8) rows, reading each
/// distinct expert's weights once per step. Bit-identical to calling
/// superroc_fp4_expert_ffn_dev_situ once per row (and to
/// superroc_fp4_expert_ffn_dev_batch_situ with the same arguments).
/// Refused with SUPERROC_FP4_ERR_ARG when rows*n_used > 64 or the geometry
/// is otherwise not covered, so the caller can fall back to a per-row loop;
/// a refusal has queued nothing that is read.
int superroc_fp4_expert_ffn_dev_union_situ(
    int qtype, const void* gate_up, const void* down, const float* x,
    const int* ids_d, const float* weights_d, int rows, int n_used,
    int n_expert, int k, int n_ff, float beta, float lb, float* y,
    hipStream_t stream = nullptr, int quantize_x = 1);

/// rows fold: batch SITU against a caller-held Q8_1 copy of the rows input
/// (xq rows*k codes, xd rows*k/32 scales, token-major like the batch input).
/// Skips the batch x-quant launch; the gate/down stages are unchanged, so y
/// is bit-identical to superroc_fp4_expert_ffn_dev_batch_situ of the same
/// floats. The QFOLD_MOE gate fold still applies inside (same switch).
int superroc_fp4_expert_ffn_dev_batch_situ_xq(
    int qtype, const void* gate_up, const void* down, const int8_t* xq,
    const float* xd, const int* ids_d, const float* weights_d, int rows,
    int n_used, int n_expert, int k, int n_ff, float beta, float lb, float* y,
    hipStream_t stream = nullptr);

/// rows fold: union SITU against a caller-held Q8_1 copy of the rows input.
/// Same contract as the batch _xq entry; bit-identical to
/// superroc_fp4_expert_ffn_dev_union_situ of the same floats.
int superroc_fp4_expert_ffn_dev_union_situ_xq(
    int qtype, const void* gate_up, const void* down, const int8_t* xq,
    const float* xd, const int* ids_d, const float* weights_d, int rows,
    int n_used, int n_expert, int k, int n_ff, float beta, float lb, float* y,
    hipStream_t stream = nullptr);

/// Register the router's device status word so superroc_fp4_moe_dev_check() can
/// read it. Called once by superroc_fp4_route, when it allocates the word it
/// owns.
void superroc_fp4_moe_dev_register_route_rc(int* rc_d);

/// Read the decode step's device status words (grouped FFN + router) and clear
/// them. Blocking; call ONCE per token, after the last MoE layer -- never per
/// layer.
int superroc_fp4_moe_dev_check(void);

// ---------------------------------------------------------------------------
// The small-m decode forward, for MTP verification.
// ---------------------------------------------------------------------------

/// Quantise n_tokens * k floats (token-major) into the
/// small-m path's Q8_1 pair and hand the pair back, so a caller running several
/// matrices against ONE activation pays for one quantise instead of one per
/// matrix. This is the m-row counterpart of superroc_fp4_act_prepare +
/// superroc_fp4_gemv_fp4_q8 that `Step` uses (one quantisation of st->normed
/// for every projection in the layer).
///
/// The pair is SHARED with superroc_fp4_gemv_m and superroc_fp4_expert_ffn_m --
/// both quantise into it -- so nothing may be held across a call to either. It
/// is valid from this call until the next one.
int superroc_fp4_quant_m(const float* x, int n_tokens, int k,
                         hipStream_t stream, const int8_t** xq,
                         const float** xd);

/// The same quantisation into the caller's buffers (n_tokens * k bytes,
/// n_tokens * k / 32 floats), for an activation that other quantisations come
/// between.
int superroc_fp4_quant_to(const float* x, int n_tokens, int k, int8_t* xq,
                          float* xd, hipStream_t stream);

/// Nine to 64 rows of k values quantised into one 16-byte aligned scratch
/// block of m * (k + k / 8) bytes; xq and xd point into it.
int superroc_fp4_quant_tiles(const float* x, int m, int k, void* scratch,
                             hipStream_t stream, const int8_t** xq,
                             const float** xd);

/// superroc_fp4_gemv_q8_m for nine to 64 columns: one launch that reads each
/// weight row once. Every column has the bits of an eight-column call.
int superroc_fp4_gemv_q8_tiles(int qtype, const void* W, const int8_t* xq,
                               const float* xd, float* y, int k, int n, int m,
                               hipStream_t stream);

/// Matvec of n rows against m activation columns (m = 1..4), reading each
/// weight row ONCE for all columns -- llama.cpp's `mul_mat_vec_q` with
/// ncols_dst <= 8. The activation is quantised to Q8_1 first; y is [m][n]
/// token-major, y[t * n + row]. ROCmFP4 only.
int superroc_fp4_gemv_m(int qtype, const void* W, const float* x, float* y,
                        int k, int n, int m, hipStream_t stream = nullptr);

/// As superroc_fp4_gemv_m, but against an activation the caller already holds
/// as Q8_1 (xq[k*m], xd[(k/32)*m]), so a caller running many matrices against
/// one activation quantises once.
int superroc_fp4_gemv_q8_m(int qtype, const void* W, const int8_t* xq,
                           const float* xd, float* y, int k, int n, int m,
                           hipStream_t stream = nullptr);

/// Compact draft head. head: the draft head's first `rows` rows (types 100/101,
/// k columns); compact: rows x r type 101; z: the head input projected to r
/// values (r a multiple of 32, at most 1024). Ranks every row by the compact
/// copy, writes -infinity to logits[0..rows), then the exact score of the best
/// `count` rows (same arithmetic as superroc_fp4_gemv_q8_m at m = 1) to their
/// slots. The scored set is every row at or above a 22-bit key edge that has at
/// least `count` rows above it: a superset of the best `count` (at most
/// min(rows, 2 count) rows). count == rows gives superroc_fp4_gemv_m's logits
/// bit for bit. Scratch: xq[k], xd[k/32], zq[r], zd[r/32], scores[rows],
/// ids[SUPERROC_FP4_COMPACT_IDS_WORDS(rows, count)] (selection state, then the
/// list). No host round trip; graph capture safe.
#define SUPERROC_FP4_COMPACT_SEL_WORDS 4100
#define SUPERROC_FP4_COMPACT_CAP(rows, count) \
  ((rows) < 2 * (count) ? (rows) : 2 * (count))
#define SUPERROC_FP4_COMPACT_IDS_WORDS(rows, count) \
  (SUPERROC_FP4_COMPACT_SEL_WORDS + SUPERROC_FP4_COMPACT_CAP(rows, count))
int superroc_fp4_compact_logits(int qtype, const void* head,
                                const void* compact, const float* x,
                                const float* z, int k, int r, int rows,
                                int count, int8_t* xq, float* xd, int8_t* zq,
                                float* zd, float* scores, int* ids,
                                float* logits, hipStream_t stream);

/// Flash Next FAST QKV [10240,2560] and gate [6144,2560], with one
/// prequantized input, m = 1..8. Writes two separate token-major outputs.
int superroc_fp4_dense31(const void* qkv, const void* gate, const int8_t* xq,
                         const float* xd, float* yqkv, float* yz, int m,
                         hipStream_t stream);

/// Type-101 aligned SSM output or attention Q. M=1..8.
int superroc_fp4_attn48(const void* packed, const int8_t* xq, const float* xd,
                        float* y, int k, int n, int m, hipStream_t stream);

/// Qwen4 stacked 8192+4096 two-scale FP4 input and 64 F16 rows at k=2048.
int superroc_fp4_q4_dense69(const void* packed, const int8_t* xq,
                            const float* xd, float* yqkv, float* yz,
                            const void* ab, const float* x, float* alpha_beta,
                            int m, hipStream_t stream);
/// Project Q/K/V together, or a single output with null K/V pointers.
/// Requires 576 floats of scratch per input row or 1152 per output row.
int superroc_fp4_q4_gain129(const void* w, const void* wk, const void* wv,
                            const float* x, float* scratch, float* y, float* yk,
                            float* yv, int rows, hipStream_t stream);

/// Adjacent 8-row tiles, 9–64 active rows. Scratch is 576 floats per row.
int superroc_fp4_q4_dense129(const void* packed, const float* x, float* scratch,
                             float* yqkv, float* yz, const void* ab,
                             float* alpha_beta, int rows, hipStream_t stream);

/// Qwen4 FAST SSM output with 2048 rows at k=4096.
int superroc_fp4_q4_out69(const void* packed, const int8_t* xq, const float* xd,
                          float* y, int m, hipStream_t stream);

/// Like alpha32, with QKV and gate in the aligned dense47::Pack layout.
int superroc_fp4_dense47(const void* packed, const int8_t* xq, const float* xd,
                         float* yqkv, float* yz, const void* ab, const float* x,
                         float* alpha_beta, int m, hipStream_t stream);

/// DENSE31 plus 96 stacked F16 rows over the original float input (m by 2560).
/// ab and x must be 16-byte aligned. All outputs are separate F32 allocations.
int superroc_fp4_alpha32(const void* qkv, const void* gate, const int8_t* xq,
                         const float* xd, float* yqkv, float* yz,
                         const void* ab, const float* x, float* alpha_beta,
                         int m, hipStream_t stream);

/// Grouped expert FFN over n_tokens * n_used (token, slot) pairs, n_tokens
/// = 1..4. ids_d and weights_d are DEVICE pointers, flat and indexed s = token
/// * n_used + slot -- the per-pair expert id is read on the device, never on
/// the host. y is [n_tokens][k] token-major. No sync; call
/// superroc_fp4_expert_ffn_m_check() once afterwards for the status.
int superroc_fp4_expert_ffn_m(int qtype, const void* gate, const void* up,
                              const void* down, const float* x,
                              const int* ids_d, const float* weights_d,
                              int n_tokens, int n_used, int n_expert, int k,
                              int n_ff, float limit, float* y,
                              hipStream_t stream = nullptr);

/// superroc_fp4_expert_ffn_m on tensors moved by superroc_fp4_group_rows; xq,
/// xd may hold x quantised already.
// Internal Qwen4 WIDE65=3, VERIFY83=2 path for 9..32 decode rows.
// hidden and scratch hold rows * 4096 floats each, partial rows * 16384.
// Returns the routed sum in hidden and one scalar 1 per row in scratch.
int superroc_fp4_q4_batch_expert128(const void* gate, const void* up,
                                    const void* down, const float* x,
                                    const int* ids, const float* weights,
                                    int rows, float* hidden, float* scratch,
                                    float* partial, hipStream_t stream);

/// Qwen4 9..16 rows. All three FAST expert pointers must be aligned
/// and prepacked with contiguous uint4 codes followed by scale bytes.
int superroc_fp4_q4_batch_panel129(const void* gate, const void* up,
                                   const void* down, const float* x,
                                   const int* ids, const float* weights,
                                   int rows, float* hidden, float* scratch,
                                   float* partial, hipStream_t stream);

/* Nonzero when superroc_fp4_expert_ffn_grouped takes ROCmFP5 experts (file
   type 141) of this shape: each routed expert read once per round. */
int superroc_fp5_once_supported(int n_tokens, int n_used, int n_expert, int k,
                                int n_ff, int group);

int superroc_fp4_expert_ffn_grouped(int qtype, const void* gate, const void* up,
                                    const void* down, const float* x,
                                    const int* ids_d, const float* weights_d,
                                    int n_tokens, int n_used, int n_expert,
                                    int k, int n_ff, float limit, float* y,
                                    const int8_t* xq, const float* xd,
                                    int group, hipStream_t stream);
/// Two stacks of the grouped expert FFN. Each stack has its type and its
/// place table: place[e] is the index in that stack, or SUPERROC_FP4_NO_EXPERT.
/// Gate and up of the low stack run first, then the high stack; the high
/// down stage adds onto y. Qwen4 shape, 4 to 64 tokens. The 2560 -> 640 ->
/// 2560 shape with 512 experts and 6, 7, 8 or 10 slots takes 1 to 8 tokens
/// and only the fused launches.
int superroc_fp4_expert_ffn_placed(
    int low_type, const void* gate_low, const void* up_low,
    const void* down_low, const int* place_low, int high_type,
    const void* gate_high, const void* up_high, const void* down_high,
    const int* place_high, const float* x, const int* ids_d,
    const float* weights_d, int n_tokens, int n_used, int n_expert, int k,
    int n_ff, float limit, float* y, const int8_t* xq, const float* xd,
    int group, int fused, hipStream_t stream);
/// Moves a row-major FP4 tensor of `rows` rows to groups of `group` rows, in
/// place: inside a group the blocks go from [row][block] to [block][row], so a
/// wave's rows read contiguous bytes. rows counts every expert's rows and must
/// be a multiple of the group, which is a power of two.
int superroc_fp4_group_rows(void* w, int qtype, size_t rows, int cols,
                            int group, hipStream_t stream);
/// superroc_fp4_expert_ffn_m with x already quantised into xq, xd.
int superroc_fp4_expert_ffn_m_preq(int qtype, const void* gate, const void* up,
                                   const void* down, const float* x,
                                   const int* ids_d, const float* weights_d,
                                   int n_tokens, int n_used, int n_expert,
                                   int k, int n_ff, float limit, float* y,
                                   const int8_t* xq, const float* xd,
                                   hipStream_t stream = nullptr);

/// n_used == 1 and n_tokens > 1 reads each weight row once. Otherwise
/// this is superroc_fp4_expert_ffn_m. Same status word;
/// superroc_fp4_expert_ffn_m_check covers it.
int superroc_fp4_expert_ffn_shared_m(int qtype, const void* gate,
                                     const void* up, const void* down,
                                     const float* x, const int* ids_d,
                                     const float* weights_d, int n_tokens,
                                     int n_used, int n_expert, int k, int n_ff,
                                     float limit, float* y,
                                     hipStream_t stream = nullptr);

/// Read and clear the small-m path's status word. Blocking; once per verify
/// batch.
int superroc_fp4_expert_ffn_m_check(void);

// The warp-per-row variant of the plain matvec and of the grouped down
// projection. Both must agree BIT-EXACTLY with the CTA-per-row kernels above,
// which tools/superroc_fp4_gemv_q8_test.cpp checks, and
// SUPERROC_FP4_GEMV_VARIANT=1 makes the shipped entry points use them (default
// 0, so nothing changes unset).
int superroc_fp4_gemv_fp4_q8_rows(int qtype, const void* W, int slot, float* y,
                                  int k, int n, int block,
                                  hipStream_t stream = nullptr);
int superroc_fp4_expert_ffn_dev_tuned(int qtype, const void* gate,
                                      const void* up, const void* down,
                                      const float* x, const int* ids_d,
                                      const float* weights_d, int n_used,
                                      int n_expert, int k, int n_ff,
                                      float limit, float* y, int block,
                                      hipStream_t stream = nullptr);
int superroc_fp4_expert_ffn_dev_rows(int qtype, const void* down,
                                     const int* ids_d, const float* weights_d,
                                     int n_used, int n_expert, int k, int n_ff,
                                     float* y, int block,
                                     hipStream_t stream = nullptr);

/// Test-only: the small-m path's hs scratch.
int superroc_fp4_moe_hs_m_peek(float* out, int n);

/// Test-only: copy the grouped expert FFN's hs scratch back to the host.
int superroc_fp4_moe_hs_peek(float* out, int n);

/// Copy a slot's quantised activation back to the host (test-only diagnostic).
int superroc_fp4_q8_peek(int slot, int8_t* qs_out, float* ds_out, int k);

/// Test-only: the last small-m quantisation (qs_m / ds_m), which holds hq
/// and hd after a grouped expert FFN.
int superroc_fp4_q8m_peek(int8_t* qs_out, float* ds_out, int n);

/// Pre-grow the small-m verify Q8 buffer (m * k floats). No-op once
/// the capacity is enough. Not safe to call inside a captured graph.
int superroc_fp4_verify_m_reserve(int total);

/// Matvec of n rows against m = 2..32 token-major activation rows.
/// y[t * n + row] matches m calls to superroc_fp4_gemv_fp4 bitwise. Returns
/// SUPERROC_FP4_ERR_ARG (no allocation) when the reserve is short.
int superroc_fp4_gemv_verify_m(int qtype, const void* W, const float* x,
                               float* y, int k, int n, int m,
                               hipStream_t stream = nullptr);

/// Super Roc QVO: superroc_fp4_gemv_verify_m without its input quantisation. It
/// reuses the Q8 copy the calling stream's set already holds and refuses
/// (SUPERROC_FP4_ERR_ARG) unless the last verify_m quantisation in that set was
/// of this same x, m and k. For the second and later members of a projection
/// group that share one input; bit-identical to superroc_fp4_gemv_verify_m.
int superroc_fp4_gemv_verify_m_xq(int qtype, const void* W, const float* x,
                                  float* y, int k, int n, int m,
                                  hipStream_t stream = nullptr);

/// Where a launch may write the Q8_1 copy of x itself (m = 2..8 rows of k
/// values, as superroc_fp4_quant_q8 lays them out): *xq and *xd are the set's
/// own rows, and superroc_fp4_gemv_verify_m_xq takes them as the copy of x from
/// here on. The caller queues that launch next on the stream.
int superroc_fp4_verify_xq_map(const float* x, int k, int m, int8_t** xq,
                               float** xd, hipStream_t stream = nullptr);

/// rows fold: superroc_fp4_gemv_verify_m against a caller-held Q8_1 copy
/// (xq/k rows of k int8 codes, xd/k rows of k/32 scales, both token-major
/// [m][k] like the verify_m input). The GEMV is the same ls1 rows kernel
/// verify_m runs, so y is bit-identical to superroc_fp4_gemv_verify_m of the
/// same floats; no quantisation launch, no slot state, no vq tracking.
int superroc_fp4_gemv_verify_m_q(int qtype, const void* W, const int8_t* xq,
                                 const float* xd, float* y, int k, int n, int m,
                                 hipStream_t stream = nullptr);

// Strided verify GEMVs, no staging launch.
// x holds m rows of k floats at stride x_stride; y holds m rows of n floats
// at stride y_stride. Bit-identical to verify_m of the same floats.
int superroc_fp4_gemv_verify_m_strided(int qtype, const void* W, const float* x,
                                       int x_stride, float* y, int y_stride,
                                       int k, int n, int m,
                                       hipStream_t stream = nullptr);

// Strided-output verify_m_q. xq/xd are the
// contiguous [m][k] fold buffers; y holds m rows of n floats at stride
// y_stride. Bit-identical to verify_m_q, no staging launch.
int superroc_fp4_gemv_verify_m_q_strided(int qtype, const void* W,
                                         const int8_t* xq, const float* xd,
                                         float* y, int y_stride, int k, int n,
                                         int m, hipStream_t stream = nullptr);

// Up to 6 independent rows-verify GEMVs in
// one launch (the five F2 input projections of a rows pass). Per matrix: FP4
// weights W with row stride row_bytes, the caller-held Q8_1 activation
// (xq/xd, [m][k] token-major like the fold buffers), output y ([m][n]
// token-major at row stride y_stride), k inputs, n outputs. Every row of
// every matrix keeps its own block with the verify_mt body (same wave walk,
// same sums, same stores), so y is bit-identical to one
// superroc_fp4_gemv_verify_m_q per matrix; only the launch is shared.
struct superroc_fp4_verify_list_item {
  int qtype;
  const void* w;
  unsigned long long row_bytes;
  const int8_t* xq;
  const float* xd;
  float* y;
  int k;
  int n;
  int y_stride;
};
int superroc_fp4_gemv_verify_list_q(int count,
                                    const superroc_fp4_verify_list_item* items,
                                    int m, hipStream_t stream = nullptr);

// Up to 6 Q8_0 rows-verify GEMVs in one launch (the five F2 input projections
// of a rows pass when they are Q8_0). Per matrix: Q8_0 weights W with row
// stride row_bytes (k/32 34-byte blocks: half scale, then 32 int8 codes),
// the caller-held Q8_1 activation (xq/xd, [m][k] token-major like the fold
// buffers), output y ([m][n] token-major at row stride y_stride), k inputs,
// n outputs. Every row of every matrix keeps its own block with the Q8
// verify body (same wave walk, same sums, same stores), so y is
// bit-identical to one count-1 launch per matrix; only the launch is shared.
int superroc_q8_gemv_verify_list_q(int count,
                                   const superroc_fp4_verify_list_item* items,
                                   int m, hipStream_t stream = nullptr);

/// Exhaustively check the FP4 nibble -> int8 perm codebook against
/// 2 * superroc_fp4_rocmfp4_code. Returns the number of disagreeing byte lanes
/// (0 = good), or -1 on a HIP failure.
int superroc_fp4_gemv_q8_codebook_check(void);

// ---------------------------------------------------------------------------
// Slot-set ownership. Every Q8/MoE/verify scratch buffer above exists
// once per SET, and streams attach to sets 1:1, so two decode streams can
// never share scratch -- except a session's helper (drafter) stream, which
// is ALIASED to its owner's set. Existing entries keep their
// signatures and resolve the calling stream's set internally, attaching
// lazily; when no set is free they refuse at once with -SUPERROC_FP4_ERR_BUSY
// and the caller declines to its eager fallback -- nothing in
// production waits. At `-j 1` everything resolves to set 0 and is
// bit-identical.
// ---------------------------------------------------------------------------

/// Ownership revision: alias + refuse-at-once + wait-only test entry.
/// The unit test ifdefs the new cases on this.
#define SUPERROC_FP4_SLOT_HAS_ALIAS 1

/// Ensure at least N slot sets exist (1..64; out of range clamps). Pre-sizing
/// for a server's sessions; grows only, so existing owners keep their
/// indices, and repeating with any N is a no-op. Never fails, never
/// renumbers: always returns SUPERROC_FP4_OK.
int superroc_fp4_slot_sets_configure(int n);

/// The configured set count (1 before any configure call).
int superroc_fp4_slot_sets_count(void);

/// Attach `stream` to a free set and return its index (>= 0). Idempotent for
/// an attached stream; an aliased helper resolves to its owner's set. When
/// no set is free, refuses at once with -SUPERROC_FP4_ERR_BUSY (one WARN per
/// stream on stderr, counted by superroc_fp4_slot_refuse_count); never waits.
/// Host-side only; legal inside capture.
int superroc_fp4_slot_stream_attach(hipStream_t stream);

/// Attach that names the declining launch in the WARN
/// (`func`, e.g. __func__, and the tensor width, e.g. k) so a fallback is
/// diagnosable. Production attach sites use this; the plain attach labels
/// the WARN with its own name.
int superroc_fp4_slot_stream_attach_at(hipStream_t stream, const char* func,
                                       long width);

/// Load-time attach. Same resolution as attach_at, but with no free
/// set it grows the table by one set (up to 64) instead of refusing,
/// configured or not. The caller must warm the set's buffers before any
/// step (a first hipMalloc inside a captured decode step poisons the
/// capture); in-launch callers must keep using attach_at, which never
/// grows. Past the cap this refuses exactly like attach_at (same WARN,
/// same counter).
int superroc_fp4_slot_stream_attach_grow(hipStream_t stream, const char* func,
                                         long width);

/// The waiting attach. Unit test only: same resolution, but an unseen stream
/// with no free set blocks until a detach frees one. Production must never
/// call this.
int superroc_fp4_slot_stream_attach_wait(hipStream_t stream);

/// Alias `helper` (a session's drafter/helper stream) to `owner`'s set.
/// The owner must already be attached; the helper must not own a set and the
/// owner must not itself be aliased. Idempotent for the same pair; returns
/// the owner's set, or SUPERROC_FP4_ERR_ARG. Register where the helper is
/// created, remove (via detach) where it is destroyed.
int superroc_fp4_slot_stream_alias(hipStream_t helper, hipStream_t owner);

/// Release `stream`'s set, waking one waiter, and remove its aliases in both
/// directions (as helper and as owner). Returns SUPERROC_FP4_ERR_ARG when the
/// stream is neither attached nor aliased. Call before destroying the
/// stream: a destroyed address that HIP later reuses would otherwise inherit
/// the old set.
int superroc_fp4_slot_stream_detach(hipStream_t stream);

/// Lifetime count of slot hipMallocs (every set, plus SwiGLU pairs via
/// superroc_fp4_slot_count_alloc). Warmup moves it; decode must not.
unsigned long superroc_fp4_slot_alloc_count(void);

/// Count one allocation performed outside this TU (the SwiGLU pairs).
void superroc_fp4_slot_count_alloc(void);

/// Lifetime count of attaches that waited for a free set, and their total
/// wait in microseconds. Only the test's attach_wait entry waits; the gates
/// assert both are 0 in production (serve with SUPERROC_FP4_SLOT_TRACE=1 to log
/// each wait to stderr).
unsigned long superroc_fp4_slot_wait_count(void);
unsigned long superroc_fp4_slot_wait_us(void);

/// Lifetime count of at-once refusals (-SUPERROC_FP4_ERR_BUSY). The gates
/// assert this is 0; each refusal also logs one SUPERROC_FP4_SLOT_REFUSE line
/// per stream to stderr.
unsigned long superroc_fp4_slot_refuse_count(void);

/// Test-only: entries currently in the stream->set map and in the alias map.
int superroc_fp4_slot_debug_map_size(void);
int superroc_fp4_slot_debug_alias_size(void);

/// Pre-grow every set's five Q8 slots to k plus the verify pair to 8*k,
/// launching the same warm quant as before. Load-time, outside any capture.
int superroc_fp4_slots_warm_q8(int k, hipStream_t stream);

/// Pre-grow every set's single-token MoE hs (hs_elems floats), small-m MoE hs
/// (hs_m_elems) and m-pair (m_total). Zeros are a no-op (dense models).
int superroc_fp4_slots_warm_moe(int hs_elems, int hs_m_elems, int m_total);

/// Read and clear one set's single-token MoE status word (+ the registered
/// router word). The bare check() aggregates over every set for callers that
/// do not name one (Flash-Next, prefill, tools).
int superroc_fp4_moe_dev_check_set(int set);

/// Stream-ordered check. The arena stream is non-blocking, so a
/// default-stream DtoH can read the word before this token's kernels ran
/// (proven on the test machine: STALE_STATUS missed 1/200 same-token
/// checks); draining the stream first makes the same token's check report
/// its own error. The decode path (never captured for MoE) uses this;
/// callers that already synced (Flash-Next) keep the bare check.
#define SUPERROC_FP4_SLOT_HAS_STREAM_CHECK 1
int superroc_fp4_moe_dev_check_set_on_stream(int set, hipStream_t stream);

/// Read and clear one set's small-m status word; the bare check aggregates.
int superroc_fp4_expert_ffn_m_check_set(int set);

/// Stream-ordered small-m check, mirroring the decode
/// wrapper: the prefill MoE kernels run on the non-blocking arena stream,
/// so the bare aggregate read can precede them and miss a bad-router-id
/// error (same stale class as R6). Prefill names its own set, which also
/// stops one session's prefill clearing another session's word.
#define SUPERROC_FP4_SLOT_HAS_STREAM_MCHECK 1
int superroc_fp4_expert_ffn_m_check_set_on_stream(int set, hipStream_t stream);

/// Test-only peeks for one set; the bare peeks read set 0.
int superroc_fp4_moe_hs_peek_set(int set, float* out, int n);
int superroc_fp4_moe_hs_m_peek_set(int set, float* out, int n);
int superroc_fp4_q8_peek_set(int set, int slot, int8_t* qs_out, float* ds_out,
                             int k);

// Device-only pieces of the union path: the plan (plan[0] = D distinct
// experts, plan[1+d] the expert id, plan[65+d] its pair count,
// plan[129+d*64+i] the pair index row * n_used + slot) and the combine (the
// weighted sum over each row's experts).
int superroc_fp4_moe_union_plan_only(const int* ids_d, int rows, int n_used,
                                     int n_expert, int* plan_d, int* rc_d,
                                     hipStream_t stream);
// The same plan for up to 256 experts, built by all threads at once (more
// experts take superroc_fp4_moe_union_plan_only).
int superroc_fp4_moe_union_plan_planes(const int* ids_d, int rows, int n_used,
                                       int n_expert, int* plan_d, int* rc_d,
                                       hipStream_t stream);
int superroc_fp4_moe_union_combine_only(const float* partial,
                                        const float* weights_d, float* y,
                                        int rows, int n_used, int k,
                                        hipStream_t stream);

// Wide routed-expert kernels (inkling2_moe_wide.hip) for 1..8 rows that read
// each distinct expert's weights once. Fixed geometry: k = 2304, n_ff = 1152,
// ROCmFP4 weights (rb 1296/648) or Q8_0 weights (rb 2448/1224, fused unless
// SUPERROC_INK_Q8_FUSED=0). The gate + up step writes each pair's Q8_1
// hidden row (hq [pairs][n_ff], hd [pairs][n_ff / 32]); the down step writes
// the unweighted partials [pairs][k] in the plan's order. max_distinct sizes
// the down grid; blocks beyond the plan's count return at once.
int superroc_ink_moe_wide_gate(const void* gate_up, size_t rb_k,
                               const int* ids_d, int rows, const int8_t* xq,
                               const float* xd, int8_t* hq, float* hd, int n_ff,
                               int n_used, int n_expert, int k, float beta,
                               float lb, int* rc_d, hipStream_t stream);
int superroc_ink_moe_wide_down(int qtype, const void* down, size_t rb_ff,
                               const int8_t* hq, const float* hd,
                               float* partial, const int* plan_d,
                               int max_distinct, hipStream_t stream);
// The gate + up step fed by the union plan (built before the launch):
// byte-equal outputs, the distinct list read instead of rebuilt.
int superroc_ink_moe_wide_gate_plan(const void* gate_up, size_t rb_k,
                                    const int* plan_d, int rows,
                                    const int8_t* xq, const float* xd,
                                    int8_t* hq, float* hd, int n_ff, int n_used,
                                    int k, float beta, float lb, int qtype,
                                    hipStream_t stream);
// The union plan (same layout and order as superroc_fp4_moe_union_plan_only)
// built by one thread per pair.
int superroc_ink_moe_wide_plan(const int* ids_d, int rows, int n_used,
                               int n_expert, int* plan_d, int* rc_d,
                               hipStream_t stream);

#ifdef __cplusplus
}
#endif