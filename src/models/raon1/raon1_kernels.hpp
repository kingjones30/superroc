// raon1_kernels.hpp — the GPU operators of Raon-1 mini that no other family
// already provides.
//
// Everything else in the decode step reuses an existing kernel: the RDA block
// is ling3's KDA (conv, gate/beta, L2 norm, delta scan, out norm+gate), the
// MLA block is ling3's absorbed NoPE attention, the projections are the Q8_0 /
// F32 GEMVs under src/models/qwen/hip, the router is inkling2's fused
// sigmoid+bias top-k and the SiTU epilogue is inkling2's SiTU kernel. This
// file owns only:
//   * the 4-stream hyper-connection residual and the stream mean,
//     including the Helmert combination matrix;
//   * the erase/write gate folded into V (the softplus ratio);
//   * the merged gate|up expert projection, whose output stride (2 * n_ff per
//     slot) differs from the expert row count, so inkling2's grouped GEMV
//     cannot express it;
//   * the prompt-pass forms of the above (a token axis), the F32 small-matrix
//     GEMM for the BF16-born weights, and the expert grouping of the batched
//     MoE: the slot sort, the activation gather, the Q5_0 grouped GEMM and
//     the router-weighted expert sum.
//
// Arithmetic follows reference.cpp operator by operator: the reference sums
// the selector dot product, the stream mixes and the Helmert products in
// double and rounds once, so the hyper-connection kernel does the same. Every
// prompt-pass operator runs the decode-step body per token, so a prompt
// processed token by token and the same prompt batched agree op for op.

#ifndef SUPERROC_MODELS_RAON1_KERNELS_HPP_
#define SUPERROC_MODELS_RAON1_KERNELS_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

namespace superroc::models::raon1::gpu {

/// Selector and combination matrix of one hyper-connection site.
///
/// The selector GEMV (`mixes_in = fn . flat`) is a separate launch; this
/// kernel finishes the site:
///   rms   = sqrt(mean(flat^2) + hc_eps)
///   mixes = mixes_in / rms
///   pre[i]  = sigmoid(mixes[i] * scale[0] + base[i])
///   post[i] = hc_magnitude * sigmoid(mixes[hc+i] * scale[1] + base[hc+i])
///   z[j][k] = mixes[2*hc + j*nm + k] * scale[2] + base[2*hc + j*nm + k]
///   e = H z H^T with the Helmert matrix H[hc][nm]
///   chart_base(a,b) = (a==b ? 0.5 : 0) + 0.5/hc
///   rho = 1 + max(0, max over (a,b) of -(e[a][b] / chart_base(a,b)))
///   comb[a][b] = (e[a][b]/rho + chart_base(a,b) - I(a,b)) * sigmoid(scale[3])
///                + I(a,b)
/// `flat` is the stream block (hc*H values, stream major); n = hc*H.
/// n_tokens > 1 is the prompt pass: token t reads flat + t*n and writes its
/// row of every output (mixes [n_tokens][mix], pre / post [n_tokens][hc],
/// comb [n_tokens][hc*hc]), one block per token.
void hc_pre(const float* flat, const float* mixes_in, const float* base,
            const float* scale, const float* helmert, int hc, int mix, int n,
            float hc_eps, float hc_magnitude, float* mixes, float* pre,
            float* post, float* comb, int n_tokens, hipStream_t stream);

/// cur[t][d] = sum_s streams[t][s][d] * pre[t][s], terms added in stream
/// order; n_tokens rows.
void mix_streams(const float* streams, const float* pre, float* cur, int hc,
                 int H, int n_tokens, hipStream_t stream);

/// out[t][dst][d] = sum_src comb[t][dst][src]*streams[t][src][d]
///                  + branch[t][d]*post[t][dst], in source order. streams and
/// out are [n_tokens][hc][H]; comb / post / branch carry one row per token.
void hc_post(const float* streams, const float* comb, const float* post,
             const float* branch, float* out, int hc, int H, int n_tokens,
             hipStream_t stream);

/// out[t][d] = (sum_s streams[t][s][d]) * (1/hc), the head input; n_tokens
/// rows (one for the decode step).
void stream_mean(const float* streams, float* out, int hc, int H, int n_tokens,
                 hipStream_t stream);

/// streams[t][s][d] = emb[t][d] for every stream: the embedding starts every
/// stream; n_tokens rows.
void repeat_streams(const float* emb, float* streams, int hc, int H,
                    int n_tokens, hipStream_t stream);

/// v[t][c] *= exp(softplus(-beta[t][h]) - softplus(-(beta[t][h] +
/// delta[t][h]))) with h = c / hd, the erase/write ratio folded into V, one
/// block per token (v [n_tokens][inner], beta / delta [n_tokens][heads]).
/// `beta` is the raw ssm_beta projection (the sigmoid is ling3's
/// kda_gate_beta's job).
void d5_vfac_apply(float* v, const float* beta, const float* delta, int heads,
                   int hd, int inner, int n_tokens, hipStream_t stream);

/// Merged gate|up expert projection on Q8_0 weights stored as one
/// [expert][2*n_ff][K] stack (expert e's gate rows, then its up rows):
///   for slot s with expert id ids[s] and row m < n_ff:
///     out[s*(2*n_ff) + m]      = <gate[ids[s]][m], x>
///     out[s*(2*n_ff) + n_ff+m] = <up[ids[s]][m],   x>
/// so the inkling2 SiTU kernel's [gate|up] slot layout comes straight out.
/// The prompt pass runs the same stack through the batched quant GEMM.
void gateup_experts_q8(const void* gate_up_w, const float* x, const int* ids,
                       float* out, int n_slots, int n_ff, int K,
                       hipStream_t stream);

// ---------------------------------------------------------------------------
// The Q4_K_M artifact. Its expert gate/up tensors are Q4_K and twelve of
// its ffn_down_exps are Q5_0; the ling3 embedding row does not decode Q4_K.
// The K-quant rows go through the qwen package's decoders
// (src/models/qwen/hip/quant_ops.hpp: DecodeQuantSub16 and the warp row-dot
// QuantWarpBlockDot, the same arithmetic LaunchGEMV's kHipQuantDirect route
// runs for every other Q4_K / Q6_K projection); Q5_0 has no decoder in any
// shared package, so its block decode is written here.
// ---------------------------------------------------------------------------

/// Embedding row of a Q4_K table [n_vocab][n_embd]: out[t][j] =
/// (d*sc)*q - dmin*m, the qwen DecodeQuantSub16 decode of each 16-value
/// sub-block, for token ids[t]. One block per token.
void embedding_row_q4k(const void* table, int n_embd, const int* ids,
                       int n_tokens, float* out, hipStream_t stream);

/// gateup_experts_q8's contract on Q4_K weights: one warp per (slot, row),
/// each dot the qwen QuantWarpBlockDot of the expert's row.
void gateup_experts_q4k(const void* gate_up_w, const float* x, const int* ids,
                        float* out, int n_slots, int n_ff, int K,
                        hipStream_t stream);

/// Grouped Q5_0 expert GEMV (block_q5_0: half d, 4 high-bit bytes, 16 low
/// nibbles; value = d * ((lo | hi) - 16)), experts stacked [expert][n_out][K]:
///   out[s*n_out + m] = <down[ids[s]][m], x[s*K + .]>
/// One warp per output row, one 32-block per lane, the Q8_0 kernel's shape.
void down_experts_q5_0(const void* down_w, const float* x, const int* ids,
                       float* out, int n_slots, int n_out, int K,
                       hipStream_t stream);

// ---------------------------------------------------------------------------
// The prompt pass: the batched forms and the expert grouping.
// ---------------------------------------------------------------------------

/// y[t][m] = sum_k x[t][k] * w[m][k] for F32 weights and activations (the
/// BF16-born selector / decay-gate projections after their lossless load-time
/// widening). A 64-token x 32-row tile with a 32-wide K stage, each output
/// accumulated in k order. x [batch][K], w [M][K], y [batch][M].
void f32_gemm(const float* x, const float* w, float* y, int batch, int M, int K,
              hipStream_t stream);

/// Sorts the routed slots of a chunk by expert. ids is [n_tokens * n_used]
/// (token-major). Writes offsets [n_expert + 1] (expert e owns compact slots
/// [offsets[e], offsets[e+1])), slot_pos [n_tokens * n_used] (the compact
/// position of every original slot) and slot_tok [n_tokens * n_used] (the
/// token of every compact slot). Original slot order is kept inside an
/// expert, so the sort is a deterministic function of ids.
void moe_group(const int* ids, int n_tokens, int n_used, int n_expert,
               int* offsets, int* slot_pos, int* slot_tok, hipStream_t stream);

/// dst[j][.] = src[slot_tok[j]][.] for j < n_rows: the activation gather of
/// one expert's compact slots (rows of `row` floats).
void gather_rows(const float* src, int row, const int* slot_tok, int n_rows,
                 float* dst, hipStream_t stream);

/// Q5_0 expert down projection of one expert's compact slots, the batched
/// form of down_experts_q5_0: x [n_slots][K] (the SiTU rows), weights the
/// expert's [n_out][K] block_q5_0 matrix, out [n_slots][n_out]. One warp per
/// (output row, slot tile of up to 16): the weight row is decoded once per
/// tile and every slot's dot runs the decode kernel's exact block and lane
/// arithmetic, so each output equals the per-slot kernel's.
void down_experts_q5_0_grouped(const void* down_w, const float* x, int n_slots,
                               int n_out, int K, float* out,
                               hipStream_t stream);

/// y[t][i] = sum_s weights[t*n_used + s] * down[slot_pos[t*n_used + s]][i],
/// s ascending -- inkling2's MoeSum order, over the compact expert outputs
/// (down [slots][n]); one thread per (t, i).
void moe_sum_batch(const float* down, const int* slot_pos, const float* weights,
                   float* y, int n_used, int n, int n_tokens,
                   hipStream_t stream);

// ---------------------------------------------------------------------------
// The MLA absorb matvecs, batched over the rows of a verify chunk.
//
// Both read the row-transposed copies built at load (a pure copy of the
// loaded values, stored BF16 only when every value is BF16-exact and F32
// otherwise), so each weight byte is read once per call and serves all m
// rows. Each output keeps its own ascending dot order, the one the split-K
// prep / reduce kernels run.
// ---------------------------------------------------------------------------

/// q_abs[row][h][r] = sum_i wT[h][i][r] * q[row][h][i], i ascending.
/// wT is [n_head][nope][kv] (wk_b transposed per head); q is
/// [m][q_tok][head_k] with the non-rotated dims first; q_abs is
/// [m][n_head][kv]. w_bf16 != 0 selects the BF16 copy. 1 <= m <= 4.
void mla_absorb_q(const void* wT, int w_bf16, const float* q, float* q_abs,
                  int n_head, int nope, int kv, int head_k, int q_tok, int m,
                  hipStream_t stream);

/// out[row][h][r] = sigmoid(gate[row][h]) * (dot * inv[row][h]) with
/// dot = sum_j wT[h][j][r] * lat[row][h][j], j ascending -- the split-K
/// reduce's de-absorption exactly. wT is [n_head][kv][head_v] (wv_b
/// transposed per head); lat is [m][n_head][kv], inv [m][n_head],
/// gate [m][g_tok], out [m][o_tok]. w_bf16 != 0 selects the BF16 copy.
/// `unroll` is the kv loads issued ahead of the accumulate chain: 8 by
/// default, 1 is the one-load-per-step statement; every value keeps its
/// ascending kv accumulation order and the same expression, so the output
/// is bit-identical across unrolls (the unit test gates that).
void mla_absorb_out(const void* wT, int w_bf16, const float* lat,
                    const float* inv, const float* gate, float* out, int n_head,
                    int head_v, int kv, int m, std::int64_t g_tok,
                    std::int64_t o_tok, hipStream_t stream, int unroll = 8);

}  // namespace superroc::models::raon1::gpu

#endif  // SUPERROC_MODELS_RAON1_KERNELS_HPP_
