// ling3-gemv-q4q5-test -- the Ling-3.2-air quants (Q4_0 / Q4_1 / Q5_0) on the
// Ling 3 decode path, against CPU references, BEFORE the 73 GB file runs.
//
// Same discipline as tools/ling3_gemv_q8_test.cpp: a page fault in a decode
// kernel resets the GPU and kills every live seat, so this is its own short job
// on an idle GPU and has to be green first. Smallest shapes first.
//
// Per type, on synthetic rows that exercise every code (random nibbles, random
// fp16 scales and minima, all 32 Q5_0 high bits random):
//
//   1. ling3_gemv (the dispatch ling3_moe.hip routes 2/3/6 through) against a
//      CPU transcription of the SAME integer arithmetic: the k_q8_1_quant
//      recipe, then per 32-value block the type's integer dot and scale. This
//      is the correctness gate -- an index, stride or scale bug is O(1) here.
//      Gate: rms-normalised error < 1e-5 (the FP4 test's bar) and the max
//      relative error over signal rows.
//   2. the same kernel against the CPU dequant x float vector (core's
//      DequantizeQ4_0 / Q4_1 / Q5_0): the price of the int8 activation, which
//      is ggml's own computation for these types (mul_mat_vec_q quantises the
//      activation to Q8_1). Reported, not gated -- see (4) for the 1e-3 gate.
//   3. ling3_gemm_fast (the batched GEMM the prompt pass runs, k_gemm_grp's
//      float path) and ling3_dequant / ops_embedding_row against the CPU
//      dequant. Gate: GEMM max rel err over signal rows <= 1e-3 (the spec's
//      "GEMV vs CPU dequant x vector" bar); dequant and embedding bit-identical
//      (memcmp), since the MLA wk_b / wv_b mirrors and the 3.2 token_embd go
//      through them.
//   4. the grouped expert FFN with a Q4_0 gate/up and a Q4_1 down
//      (ling3_expert_ffn_dev2) against the per-expert host loop
//      (ling3_expert_ffn2), run twice for determinism; the fused dense form
//      (ling3_dense_ffn_w1_2) bit-identical to the unfused pair; the shared
//      activation slot (ling3_act_prepare + ling3_gemv_fp4_q8) bit-identical
//      to ling3_gemv.
//   5. Q8_0 on the same integer path: the same three matvec checks
//      (1, the slot form, 3a-3c), the grouped FFN with Q8_0 gate/up/down against
//      the host loop, and a timing of the KDA k/v shape k=2560 n=4096 (and the
//      other Q8_0 shapes of the artifact) over a 96 MB ring of weight matrices
//      so the per-call number is not a cache hit. The integer dot is exact in
//      int32 by construction (sudot4 on two int8 operands); what the 1e-5 gate
//      leaves open is the last bit of the float products, so per shape the test
//      also reports how many output rows are BIT-IDENTICAL (memcmp) to the CPU
//      integer reference and how many of the GPU's Q8_1 codes / scales differ
//      from the CPU transcription of k_q8_1_quant. Measured on the Q4_0 / Q4_1 / Q5_0 types
//      too: about half the rows of a single-block shape are identical and the
//      rest differ in the last bit, because the GPU side is built with
//      -ffast-math (its mv / 127.f and 1.0f / d round as they please); that is
//      the same for Q8_0 and is why the gate is 1e-5 (measured ~1e-7), not
//      memcmp, for every type here.
//
// Errors are normalised by the RMS of the reference over the rows, not by each
// row's own value: with random weights some rows cancel to nearly zero and a
// per-row relative error is meaningless there. Relative error is reported over
// the rows that carry signal (|ref| > 5 % of rms).

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/ling3/kernels/ling3_gemm.hpp"
#include "src/models/ling3/kernels/ling3_gemv_q8.hpp"
#include "src/models/ling3/kernels/ling3_moe.hpp"
#include "src/models/ling3/kernels/ling3_ops.hpp"
#include "src/models/ling3/kernels/ling3_quant.hpp"

namespace {

std::uint64_t rng = 0x2545F4914F6CDD1DULL;
std::uint32_t Next() {
  rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
  return static_cast<std::uint32_t>(rng >> 32);
}

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, (msg));      \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

// A failed HIP call needs its error text: once a kernel faults the context is
// sticky, so every later hipMalloc "fails" and hides the first cause.
#define CHECK_HIP(expr, msg)                                                   \
  do {                                                                         \
    const hipError_t hip_e_ = (expr);                                          \
    if (hip_e_ != hipSuccess) {                                                \
      std::fprintf(stderr, "FAIL %s:%d  %s  (%d: %s)\n", __FILE__, __LINE__,   \
                   (msg), (int) hip_e_, hipGetErrorString(hip_e_));            \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

// Same for the kernels' LING3_* status words.
#define CHECK_RC(expr, msg)                                                    \
  do {                                                                         \
    const int ling3_rc_ = (expr);                                              \
    if (ling3_rc_ != LING3_OK) {                                               \
      std::fprintf(stderr, "FAIL %s:%d  %s  rc=%d\n", __FILE__, __LINE__,      \
                   (msg), ling3_rc_);                                          \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

int failures = 0;

std::uint16_t Fp16(float f) { return superroc::quant::FloatToFp16(f); }
float F32(std::uint16_t h) { return superroc::quant::Fp16ToFloat(h); }

/// A finite, non-zero fp16 scale in [-scale, scale] with a random sign.
std::uint16_t RandomScale(float scale) {
  const float v = (0.01f + 0.99f * (float) Next() / 4294967296.0F) * scale;
  return Fp16((Next() & 1u) ? v : -v);
}

/// n rows of k values in ggml's block layout for the type. Every nibble random,
/// scales / minima random finite fp16, Q5_0's qh fully random; Q8_0's 32 signed
/// values random.
std::vector<std::uint8_t> MakeWeights(int qtype, int k, int n) {
  const std::size_t rb = ling3_row_bytes(qtype, k);
  const int nb = k / 32;
  std::vector<std::uint8_t> w(n * rb);
  if (qtype == LING3_F32) {
    // The ssm_beta form: plain floats in [-0.5, 0.5).
    for (std::size_t i = 0; i < (std::size_t) n * rb / 4; ++i) {
      const float v = -0.5f + (float) Next() / 4294967296.0F;
      std::memcpy(w.data() + i * 4, &v, 4);
    }
    return w;
  }
  for (int r = 0; r < n; ++r) {
    std::uint8_t* row = w.data() + (std::size_t) r * rb;
    for (int b = 0; b < nb; ++b) {
      std::uint8_t* blk = row + (std::size_t) b * (std::size_t) ling3_type_size(qtype);
      if (qtype == LING3_Q8_0) {
        // block_q8_0: d fp16 | qs[32] int8 (34 B).
        for (int i = 0; i < 32; ++i) {
          blk[2 + i] = (std::uint8_t) (Next() & 0xFF);
        }
        const std::uint16_t d = RandomScale(0.5f);
        std::memcpy(blk, &d, 2);
        continue;
      }
      const int qs_off = (qtype == LING3_Q4_0) ? 2 : (qtype == LING3_Q4_1) ? 4 : 6;
      for (int i = 0; i < 16; ++i) {
        blk[qs_off + i] = (std::uint8_t) (Next() & 0xFF);
      }
      const std::uint16_t d = RandomScale(0.5f);
      std::memcpy(blk, &d, 2);
      if (qtype == LING3_Q4_1) {
        const std::uint16_t m = Fp16(-0.25f + 0.5f * (float) Next() / 4294967296.0F);
        std::memcpy(blk + 2, &m, 2);
      } else if (qtype == LING3_Q5_0) {
        for (int i = 0; i < 4; ++i) {
          blk[2 + i] = (std::uint8_t) (Next() & 0xFF);
        }
      }
    }
  }
  return w;
}

std::vector<float> MakeActivation(int k) {
  std::vector<float> x(k);
  for (int i = 0; i < k; ++i) {
    x[i] = -3.f + 6.f * (float) Next() / 4294967296.0F;
  }
  // Exact zeros (an all-zero Q8_1 block, the id = 0 branch) and a tiny value.
  for (int i = 0; i < k; i += 97) {
    x[i] = 0.f;
  }
  x[k / 2] = 1e-7f;
  return x;
}

/// k_q8_1_quant on the CPU: the signed value at the lowest index attaining the
/// max |x| sets d = mv / 127, id = 1 / d (0 when d == 0), codes = roundf(x * id).
void CpuQuantQ8_1(const std::vector<float>& x, int k, std::vector<std::int8_t>* q,
                  std::vector<float>* d) {
  q->assign(k, 0);
  d->assign(k / 32, 0.f);
  for (int b = 0; b < k / 32; ++b) {
    float ma = 0.f, mv = 0.f;
    for (int j = 0; j < 32; ++j) {
      const float v = x[b * 32 + j];
      const float a = std::fabs(v);
      if (a > ma) {  // strict: the first (lowest) index wins a tie
        ma = a;
        mv = v;
      }
    }
    const float dd = mv / 127.f;
    const float id = dd != 0.f ? 1.0f / dd : 0.f;
    (*d)[b] = dd;
    for (int j = 0; j < 32; ++j) {
      (*q)[b * 32 + j] = static_cast<std::int8_t>(std::round(x[b * 32 + j] * id));
    }
  }
}

/// ggml's 5-bit code of element `local` of a Q5_0 block: element i is
/// nibble_i | (qh bit i << 4) -- element j (< 16) is (qs[j] & 0xf) |
/// (qh bit j << 4), element 16 + j is (qs[j] >> 4) | (qh bit (16 + j) << 4).
int Q5Code(const std::uint8_t* blk, int local) {
  std::uint32_t qh = 0;
  std::memcpy(&qh, blk + 2, 4);
  const int j = local & 15;
  const std::uint8_t byte = blk[6 + j];
  if (local < 16) {
    return (int) (byte & 0x0f) | (int) (((qh >> j) << 4) & 0x10u);
  }
  return (int) (byte >> 4) | (int) ((qh >> (j + 12)) & 0x10u);
}

int Code(int qtype, const std::uint8_t* blk, int local) {
  if (qtype == LING3_Q8_0) return (int) (std::int8_t) blk[2 + local];  // already signed
  const int qs_off = (qtype == LING3_Q4_0) ? 2 : (qtype == LING3_Q4_1) ? 4 : 6;
  const std::uint8_t byte = blk[qs_off + (local & 15)];
  const int nib = (local < 16) ? (int) (byte & 0x0f) : (int) (byte >> 4);
  if (qtype == LING3_Q5_0) return Q5Code(blk, local);
  return nib;
}

/// What the kernel computes, written out: per block the integer dot of the
/// type's codes against the Q8_1 codes, the code sum for the bias / minimum,
/// and the scales in the kernel's association.
float RefInteger(int qtype, const std::uint8_t* wrow, const std::vector<std::int8_t>& q,
                 const std::vector<float>& d, int k) {
  const int nb = k / 32;
  const int tsz = ling3_type_size(qtype);
  double s = 0.0;
  for (int b = 0; b < nb; ++b) {
    const std::uint8_t* blk = wrow + (std::size_t) b * tsz;
    const std::int8_t* qa = q.data() + b * 32;
    int sumc = 0, suma = 0;
    for (int i = 0; i < 32; ++i) {
      sumc += Code(qtype, blk, i) * (int) qa[i];
      suma += (int) qa[i];
    }
    std::uint16_t dh = 0, mh = 0;
    std::memcpy(&dh, blk, 2);
    const float dw = F32(dh);
    const float xd = d[b];
    if (qtype == LING3_Q4_0) {
      s += (double) ((dw * xd) * (float) (sumc - 8 * suma));
    } else if (qtype == LING3_Q4_1) {
      std::memcpy(&mh, blk + 2, 2);
      const float mw = F32(mh);
      s += (double) ((dw * xd) * (float) sumc + (mw * xd) * (float) suma);
    } else if (qtype == LING3_Q8_0) {
      // No bias, no minimum: (d_w * d_x) * sum(w * q), the vec_dot_q8_0_q8_1 form.
      s += (double) ((dw * xd) * (float) sumc);
    } else {
      s += (double) ((dw * xd) * (float) (sumc - 16 * suma));
    }
  }
  return (float) s;
}

/// CPU dequant (core's ggml decoder) x float vector.
float RefFloat(int qtype, const std::uint8_t* wrow, const std::vector<float>& x, int k) {
  std::vector<float> w(k);
  if (qtype == LING3_Q4_0) superroc::quant::DequantizeQ4_0(wrow, w.data(), k);
  else if (qtype == LING3_Q4_1) superroc::quant::DequantizeQ4_1(wrow, w.data(), k);
  else if (qtype == LING3_Q8_0) superroc::quant::DequantizeQ8_0(wrow, w.data(), k);
  else superroc::quant::DequantizeQ5_0(wrow, w.data(), k);
  double s = 0.0;
  for (int i = 0; i < k; ++i) s += (double) w[i] * (double) x[i];
  return (float) s;
}

void CpuDequantRow(int qtype, const std::uint8_t* wrow, float* out, int k) {
  if (qtype == LING3_Q4_0) superroc::quant::DequantizeQ4_0(wrow, out, k);
  else if (qtype == LING3_Q4_1) superroc::quant::DequantizeQ4_1(wrow, out, k);
  else if (qtype == LING3_Q8_0) superroc::quant::DequantizeQ8_0(wrow, out, k);
  else superroc::quant::DequantizeQ5_0(wrow, out, k);
}

struct Stats {
  double rms{0};
  double err_rms{0};     // max |y - ref| / rms(ref), rms-normalised
  double rel_signal{0};  // max |y - ref| / |ref| over signal rows
  int worst_row{0};
};

Stats Compare(const std::vector<float>& y, const std::vector<float>& ref) {
  Stats st;
  double sumsq = 0.0;
  for (std::size_t r = 0; r < ref.size(); ++r) sumsq += (double) ref[r] * (double) ref[r];
  st.rms = std::sqrt(sumsq / (ref.empty() ? 1 : ref.size()));
  const double scale = st.rms > 1e-9 ? st.rms : 1.0;
  for (std::size_t r = 0; r < ref.size(); ++r) {
    const double e = std::fabs((double) y[r] - (double) ref[r]);
    if (e / scale > st.err_rms) { st.err_rms = e / scale; st.worst_row = (int) r; }
    if (std::fabs((double) ref[r]) > 0.05 * scale) {
      st.rel_signal = std::max(st.rel_signal, e / std::fabs((double) ref[r]));
    }
  }
  return st;
}

const char* TypeName(int qtype) {
  return qtype == LING3_Q4_0 ? "Q4_0" : qtype == LING3_Q4_1 ? "Q4_1" : qtype == LING3_Q8_0 ? "Q8_0" : qtype == LING3_Q6_K ? "Q6_K" : qtype == LING3_F32 ? "F32" : "Q5_0";
}

/// Rows whose float is bit-identical (memcmp) to the CPU integer reference.
/// Reported, see the header's (5).
int CountExact(const std::vector<float>& y, const std::vector<float>& ref) {
  int rows = 0;
  for (std::size_t r = 0; r < ref.size(); ++r) {
    if (std::memcmp(&y[r], &ref[r], 4) == 0) ++rows;
  }
  return rows;
}

// ---------------------------------------------------------------------------
// 1-3: the plain matvec, the batched GEMM, dequant and the embedding row.
// ---------------------------------------------------------------------------
void RunShape(int qtype, int k, int n) {
  const std::size_t rb = ling3_row_bytes(qtype, k);
  if (rb == 0) return;
  const std::vector<std::uint8_t> w = MakeWeights(qtype, k, n);
  const std::vector<float> x = MakeActivation(k);
  std::vector<std::int8_t> q;
  std::vector<float> d;
  CpuQuantQ8_1(x, k, &q, &d);

  std::vector<float> ri(n), rf(n);
  for (int r = 0; r < n; ++r) {
    const std::uint8_t* wrow = w.data() + (std::size_t) r * rb;
    ri[r] = RefInteger(qtype, wrow, q, d, k);
    rf[r] = RefFloat(qtype, wrow, x, k);
  }

  std::uint8_t* d_w = nullptr;
  float* d_x = nullptr;
  float* d_y = nullptr;
  float* d_y2 = nullptr;
  float* d_dq = nullptr;
  const int before = failures;
  CHECK(hipMalloc(&d_w, w.size() + LING3_TAIL_PAD) == hipSuccess, "malloc W");
  CHECK(hipMalloc(&d_x, ((std::size_t) k + LING3_TAIL_PAD) * sizeof(float)) == hipSuccess, "malloc x");
  CHECK(hipMalloc(&d_y, ((std::size_t) n + LING3_TAIL_PAD) * sizeof(float)) == hipSuccess, "malloc y");
  CHECK(hipMalloc(&d_y2, ((std::size_t) n + LING3_TAIL_PAD) * sizeof(float)) == hipSuccess, "malloc y2");
  // The dequant check writes n * k floats, not n: its own buffer.
  CHECK(hipMalloc(&d_dq, ((std::size_t) n * (std::size_t) k + LING3_TAIL_PAD) * sizeof(float)) ==
            hipSuccess,
        "malloc dq");
  if (failures != before) return;
  CHECK(hipMemcpy(d_w, w.data(), w.size(), hipMemcpyHostToDevice) == hipSuccess, "H2D W");
  CHECK(hipMemcpy(d_x, x.data(), (std::size_t) k * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D x");

  // (1) ling3_gemv: the dispatch the engine uses.
  CHECK(hipMemset(d_y, 0x7f, (std::size_t) n * sizeof(float)) == hipSuccess, "poison y");
  CHECK(ling3_gemv(qtype, d_w, d_x, d_y, k, n) == LING3_OK, "ling3_gemv rc");
  CHECK(hipDeviceSynchronize() == hipSuccess, "gemv sync");
  std::vector<float> y(n);
  CHECK(hipMemcpy(y.data(), d_y, (std::size_t) n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H y");
  const Stats si = Compare(y, ri);
  const Stats sf = Compare(y, rf);
  const int exact_rows = CountExact(y, ri);
  CHECK(si.err_rms < 1e-5, "ling3_gemv != CPU integer reference (rms-normalised)");
  // Where the last-bit differences come from (reported, not gated): the GPU's
  // Q8_1 quantisation against the CPU transcription of it, codes and scales
  // separately. The GPU side is built with -ffast-math, so its `mv / 127.f`
  // and `1.0f / d` need not round as the CPU's do, and neither need the dot's
  // two products; that is why the gate is 1e-5 (measured ~1e-7) and not memcmp,
  // for the Q4_0 / Q4_1 / Q5_0 types as much as for Q8_0.
  int q_qs_diff = 0, q_ds_diff = 0;
  {
    std::vector<std::int8_t> gq(k);
    std::vector<float> gd(k / 32);
    CHECK(ling3_q8_peek(LING3_Q8_SLOT_GENERIC, gq.data(), gd.data(), k) == LING3_OK, "q8 peek");
    for (int i = 0; i < k; ++i) if (gq[i] != q[i]) ++q_qs_diff;
    for (int b = 0; b < k / 32; ++b) if (std::memcmp(&gd[b], &d[b], 4) != 0) ++q_ds_diff;
  }
  // The GEMV quantises the activation to Q8_1 like ggml's mul_mat_vec_q, so it
  // cannot be 1e-3 against an unquantised float vector: that bar is the float
  // GEMM's (below). This bound is the one tools/ling3_gemv_q8_test.cpp uses for
  // the same comparison, and it still catches a wrong scale or code.
  CHECK(sf.err_rms < 6e-2, "ling3_gemv too far from the CPU float reference (rms-normalised)");

  // The shared-slot form the attention projections use: one quantisation, then
  // ling3_gemv_fp4_q8 against it -- must be the same bytes as ling3_gemv.
  CHECK(ling3_act_prepare(d_x, k, LING3_Q8_SLOT_ATTN_NORM) == LING3_OK, "act_prepare");
  CHECK(hipMemset(d_y2, 0x7f, (std::size_t) n * sizeof(float)) == hipSuccess, "poison y2");
  CHECK(ling3_gemv_fp4_q8(qtype, d_w, LING3_Q8_SLOT_ATTN_NORM, d_y2, k, n) == LING3_OK, "slot gemv rc");
  CHECK(hipDeviceSynchronize() == hipSuccess, "slot gemv sync");
  std::vector<float> y2(n);
  CHECK(hipMemcpy(y2.data(), d_y2, (std::size_t) n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H y2");
  const int slot_diff = std::memcmp(y.data(), y2.data(), (std::size_t) n * sizeof(float)) == 0 ? 0 : 1;
  CHECK(slot_diff == 0, "slot GEMV is not bit-identical to ling3_gemv");

  // (3a) ling3_gemm_fast, the prompt pass's GEMM at m = 1, against CPU dequant x.
  CHECK(hipMemset(d_y2, 0x7f, (std::size_t) n * sizeof(float)) == hipSuccess, "poison y3");
  CHECK(ling3_gemm_fast(qtype, d_w, d_x, d_y2, k, n, 1) == LING3_OK, "gemm_fast rc");
  CHECK(hipDeviceSynchronize() == hipSuccess, "gemm_fast sync");
  std::vector<float> yg(n);
  CHECK(hipMemcpy(yg.data(), d_y2, (std::size_t) n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H yg");
  const Stats sg = Compare(yg, rf);
  CHECK(sg.rel_signal <= 1e-3, "ling3_gemm_fast vs CPU dequant x vector: max rel err > 1e-3");
  CHECK(sg.err_rms <= 1e-3, "ling3_gemm_fast vs CPU dequant x vector: rms err > 1e-3");

  // (3b) ling3_dequant against the CPU decoder: memcmp per row.
  std::vector<float> dq(n * (std::size_t) k);
  CHECK(ling3_dequant(qtype, d_w, d_dq, k, n) == LING3_OK, "dequant rc");
  CHECK(hipDeviceSynchronize() == hipSuccess, "dequant sync");
  CHECK(hipMemcpy(dq.data(), d_dq, (std::size_t) n * k * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H dq");
  std::vector<float> dq_ref(k);
  int dq_diff = 0;
  double dq_worst = 0.0;
  for (int r = 0; r < n; ++r) {
    CpuDequantRow(qtype, w.data() + (std::size_t) r * rb, dq_ref.data(), k);
    for (int i = 0; i < k; ++i) {
      const float a = dq[(std::size_t) r * k + i];
      const float b = dq_ref[i];
      if (std::memcmp(&a, &b, 4) != 0) {
        ++dq_diff;
        dq_worst = std::max(dq_worst, (double) std::fabs(a - b) / (std::fabs(b) > 1e-9 ? std::fabs(b) : 1.0));
      }
    }
  }
  CHECK(dq_diff == 0, "ling3_dequant is not bit-identical to the CPU decoder");

  // (3c) the embedding row: the 3.2 token_embd is Q4_0 and the first tensor
  // the engine reads. Rows are read by token id, so the table is the same W.
  {
    std::vector<std::int32_t> ids(n > 0 ? std::min(n, 5) : 1);
    for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = (std::int32_t) ((i * 7 + 3) % (std::uint32_t) n);
    int* d_ids = nullptr;
    float* d_emb = nullptr;
    CHECK(hipMalloc(&d_ids, ids.size() * sizeof(std::int32_t)) == hipSuccess, "malloc ids");
    CHECK(hipMalloc(&d_emb, ((std::size_t) k * ids.size() + LING3_TAIL_PAD) * sizeof(float)) == hipSuccess, "malloc emb");
    CHECK(hipMemcpy(d_ids, ids.data(), ids.size() * sizeof(std::int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D ids");
    ::ling3::ops_embedding_row(qtype, d_w, k, n, d_ids, (int) ids.size(), d_emb, (hipStream_t) nullptr);
    CHECK(hipDeviceSynchronize() == hipSuccess, "embedding sync");
    std::vector<float> emb(k * ids.size());
    CHECK(hipMemcpy(emb.data(), d_emb, emb.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H emb");
    int emb_diff = 0;
    for (std::size_t t = 0; t < ids.size(); ++t) {
      CpuDequantRow(qtype, w.data() + (std::size_t) ids[t] * rb, dq_ref.data(), k);
      for (int i = 0; i < k; ++i) {
        if (std::memcmp(&emb[t * (std::size_t) k + i], &dq_ref[i], 4) != 0) ++emb_diff;
      }
    }
    CHECK(emb_diff == 0, "ops_embedding_row is not bit-identical to the CPU decoder");
    hipFree(d_ids);
    hipFree(d_emb);
    std::printf("  %s k=%5d n=%6d  gemv: vs_int rms=%.3g rel(sig)=%.3g exact=%d/%d q8(qs diff %d, ds diff %d/%d)"
                " | vs_float rms=%.3g rel(sig)=%.3g"
                " | gemm_fast vs_float rms=%.3g rel(sig)=%.3g | dequant diff=%d | emb=%s | slot=%s\n",
                TypeName(qtype), k, n, si.err_rms, si.rel_signal, exact_rows, n, q_qs_diff, q_ds_diff, k / 32,
                sf.err_rms, sf.rel_signal,
                sg.err_rms, sg.rel_signal, dq_diff, emb_diff == 0 ? "exact" : "DIFF",
                slot_diff == 0 ? "exact" : "DIFF");
  }

  hipFree(d_w);
  hipFree(d_x);
  hipFree(d_y);
  hipFree(d_y2);
  hipFree(d_dq);
}

// ---------------------------------------------------------------------------
// 4: the grouped expert FFN with a split type, the fused dense form.
// ---------------------------------------------------------------------------
void RunGrouped(int qtype, int dqtype, int n_expert, int n_used, int k, int n_ff) {
  const std::size_t rb_k = ling3_row_bytes(qtype, k);
  const std::size_t rb_ff = ling3_row_bytes(dqtype, n_ff);
  if (rb_k == 0 || rb_ff == 0) return;
  std::vector<int> ids(n_used);
  std::vector<float> wts(n_used);
  for (int s = 0; s < n_used; ++s) {
    int e;
    bool clash;
    do {
      e = (int) (Next() % (std::uint32_t) n_expert);
      clash = false;
      for (int t = 0; t < s; ++t) if (ids[t] == e) clash = true;
    } while (clash);
    ids[s] = e;
    wts[s] = 0.05f + 0.2f * (float) Next() / 4294967296.0F;
  }
  const std::vector<std::uint8_t> gate = MakeWeights(qtype, k, n_expert * n_ff);
  const std::vector<std::uint8_t> up = MakeWeights(qtype, k, n_expert * n_ff);
  const std::vector<std::uint8_t> down = MakeWeights(dqtype, n_ff, n_expert * k);
  const std::vector<float> x = MakeActivation(k);

  std::uint8_t *d_gate = nullptr, *d_up = nullptr, *d_down = nullptr;
  float *d_x = nullptr, *d_y1 = nullptr, *d_y2 = nullptr, *d_y3 = nullptr;
  int* d_ids = nullptr;
  float* d_w = nullptr;
  const int before = failures;
  CHECK(hipMalloc(&d_gate, gate.size() + LING3_TAIL_PAD) == hipSuccess, "grouped malloc gate");
  CHECK(hipMalloc(&d_up, up.size() + LING3_TAIL_PAD) == hipSuccess, "grouped malloc up");
  CHECK(hipMalloc(&d_down, down.size() + LING3_TAIL_PAD) == hipSuccess, "grouped malloc down");
  CHECK(hipMalloc(&d_x, ((std::size_t) k + LING3_TAIL_PAD) * sizeof(float)) == hipSuccess, "grouped malloc x");
  CHECK(hipMalloc(&d_ids, (std::size_t) n_used * sizeof(int)) == hipSuccess, "grouped malloc ids");
  CHECK(hipMalloc(&d_w, (std::size_t) n_used * sizeof(float)) == hipSuccess, "grouped malloc w");
  CHECK(hipMalloc(&d_y1, ((std::size_t) k + LING3_TAIL_PAD) * sizeof(float)) == hipSuccess, "grouped malloc y1");
  CHECK(hipMalloc(&d_y2, ((std::size_t) k + LING3_TAIL_PAD) * sizeof(float)) == hipSuccess, "grouped malloc y2");
  CHECK(hipMalloc(&d_y3, ((std::size_t) k + LING3_TAIL_PAD) * sizeof(float)) == hipSuccess, "grouped malloc y3");
  if (failures != before) return;
  hipMemcpy(d_gate, gate.data(), gate.size(), hipMemcpyHostToDevice);
  hipMemcpy(d_up, up.data(), up.size(), hipMemcpyHostToDevice);
  hipMemcpy(d_down, down.data(), down.size(), hipMemcpyHostToDevice);
  hipMemcpy(d_x, x.data(), (std::size_t) k * sizeof(float), hipMemcpyHostToDevice);
  hipMemcpy(d_ids, ids.data(), n_used * sizeof(int), hipMemcpyHostToDevice);
  hipMemcpy(d_w, wts.data(), n_used * sizeof(float), hipMemcpyHostToDevice);

  const float limit = 7.0f;
  std::vector<float> y_ref(k), y_dev(k), y_again(k), y_w1(k);
  // The host loop (the streaming branch's path), split types.
  CHECK(ling3_expert_ffn2(qtype, dqtype, d_gate, d_up, d_down, d_x, ids.data(), wts.data(),
                          1, n_used, n_expert, k, n_ff, limit, d_y1) == LING3_OK, "host loop rc");
  CHECK(hipDeviceSynchronize() == hipSuccess, "host loop sync");
  CHECK(hipMemcpy(y_ref.data(), d_y1, (std::size_t) k * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H ref");
  // The grouped device-routed path, twice.
  CHECK(ling3_expert_ffn_dev2(qtype, dqtype, d_gate, d_up, d_down, d_x, d_ids, d_w,
                              n_used, n_expert, k, n_ff, limit, d_y2) == LING3_OK, "dev rc");
  CHECK(hipDeviceSynchronize() == hipSuccess, "dev sync");
  CHECK(hipMemcpy(y_dev.data(), d_y2, (std::size_t) k * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H dev");
  CHECK(ling3_expert_ffn_dev2(qtype, dqtype, d_gate, d_up, d_down, d_x, d_ids, d_w,
                              n_used, n_expert, k, n_ff, limit, d_y2) == LING3_OK, "dev rc 2");
  CHECK(hipDeviceSynchronize() == hipSuccess, "dev sync 2");
  CHECK(hipMemcpy(y_again.data(), d_y2, (std::size_t) k * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H again");
  CHECK(ling3_moe_dev_check() == LING3_OK, "dev status word");
  // The fused dense form against the unfused pair (n_used == 1, w == 1).
  std::vector<int> one_id{0};
  std::vector<float> one_w{1.f};
  int* d_one_id = nullptr;
  float* d_one_w = nullptr;
  CHECK(hipMalloc(&d_one_id, sizeof(int)) == hipSuccess, "one id");
  CHECK(hipMalloc(&d_one_w, sizeof(float)) == hipSuccess, "one w");
  hipMemcpy(d_one_id, one_id.data(), sizeof(int), hipMemcpyHostToDevice);
  hipMemcpy(d_one_w, one_w.data(), sizeof(float), hipMemcpyHostToDevice);
  CHECK(ling3_expert_ffn2(qtype, dqtype, d_gate, d_up, d_down, d_x, one_id.data(), one_w.data(),
                          1, 1, 1, k, n_ff, limit, d_y3) == LING3_OK, "unfused rc");
  CHECK(hipDeviceSynchronize() == hipSuccess, "unfused sync");
  CHECK(hipMemcpy(y_w1.data(), d_y3, (std::size_t) k * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H unfused");
  // The fused dense form admits the FP4 pair and Q4_0 / Q4_1 / Q5_0 only; Q8_0 is
  // refused with LING3_ERR_ARG before any launch (the shared expert of the 3.2
  // artifact then runs the unfused pair above, rocm_backend.cpp ffn_w1), which is
  // reported, not failed.
  const int w1_rc = ling3_dense_ffn_w1_2(qtype, dqtype, d_gate, d_up, d_down, d_x, 1, k, n_ff, limit, d_y3, 0);
  CHECK(w1_rc == LING3_OK || w1_rc == LING3_ERR_ARG, "w1 rc");
  CHECK(hipDeviceSynchronize() == hipSuccess, "w1 sync");
  int w1_diff = -1;
  if (w1_rc == LING3_OK) {
    std::vector<float> y_fused(k);
    CHECK(hipMemcpy(y_fused.data(), d_y3, (std::size_t) k * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H w1");
    w1_diff = std::memcmp(y_w1.data(), y_fused.data(), (std::size_t) k * sizeof(float)) == 0 ? 0 : 1;
    CHECK(w1_diff == 0, "ling3_dense_ffn_w1_2 is not bit-identical to the unfused pair");
  }
  hipFree(d_one_id);
  hipFree(d_one_w);

  const Stats st = Compare(y_dev, y_ref);
  int nondet = 0;
  for (int i = 0; i < k; ++i) if (y_dev[i] != y_again[i]) ++nondet;
  CHECK(st.err_rms < 1e-5, "grouped expert FFN != per-expert host loop (rms-normalised)");
  CHECK(nondet == 0, "grouped expert FFN is not run-to-run deterministic");
  std::printf("  GROUPED %s/%s n_expert=%d n_used=%d k=%d n_ff=%d  err/rms=%.3g rel(sig)=%.3g  nondet=%d/%d  w1=%s\n",
              TypeName(qtype), TypeName(dqtype), n_expert, n_used, k, n_ff, st.err_rms, st.rel_signal,
              nondet, k, w1_rc == LING3_OK ? (w1_diff == 0 ? "exact" : "DIFF") : "refused");

  hipFree(d_gate); hipFree(d_up); hipFree(d_down); hipFree(d_x); hipFree(d_ids);
  hipFree(d_w); hipFree(d_y1); hipFree(d_y2); hipFree(d_y3);
}

// ---------------------------------------------------------------------------
// 5: timing at the artifact's Q8_0 shapes, over a ring of weight matrices
// past the GPU's caches, so every call reads its weights from memory the way a
// decode token does (one KDA k or v tensor is 11 MB and 70 of them are read per
// token). Two numbers per shape: the matvec against a slot the caller already
// quantised (the kernel alone) and ling3_gemv (that plus its own k_q8_1_quant).
// ---------------------------------------------------------------------------
void RunTiming(int qtype, int k, int n, int iters) {
  const std::size_t rb = ling3_row_bytes(qtype, k);
  if (rb == 0 || n <= 0 || iters <= 0) return;
  const std::size_t one = (std::size_t) n * rb;
  // >= 96 MiB of distinct weights: no call's weights are still cached.
  int nmat = (int) (((96ull << 20) + one - 1) / one);
  if (nmat < 1) nmat = 1;
  if (nmat > 64) nmat = 64;
  const std::vector<std::uint8_t> w = MakeWeights(qtype, k, nmat * n);
  const std::vector<float> x = MakeActivation(k);
  std::uint8_t* d_w = nullptr;
  float* d_x = nullptr;
  float* d_y = nullptr;
  const int before = failures;
  CHECK(hipMalloc(&d_w, w.size() + LING3_TAIL_PAD) == hipSuccess, "t malloc W");
  CHECK(hipMalloc(&d_x, ((std::size_t) k + LING3_TAIL_PAD) * sizeof(float)) == hipSuccess, "t malloc x");
  CHECK(hipMalloc(&d_y, ((std::size_t) n + LING3_TAIL_PAD) * sizeof(float)) == hipSuccess, "t malloc y");
  if (failures != before) return;
  CHECK(hipMemcpy(d_w, w.data(), w.size(), hipMemcpyHostToDevice) == hipSuccess, "t H2D W");
  CHECK(hipMemcpy(d_x, x.data(), (std::size_t) k * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "t H2D x");
  CHECK(ling3_act_prepare(d_x, k, LING3_Q8_SLOT_ATTN_NORM) == LING3_OK, "t act_prepare");
  CHECK(hipDeviceSynchronize() == hipSuccess, "t sync");
  hipEvent_t ev0 = nullptr, ev1 = nullptr;
  CHECK(hipEventCreate(&ev0) == hipSuccess, "t event0");
  CHECK(hipEventCreate(&ev1) == hipSuccess, "t event1");
  if (failures != before) return;

  // with_quant = 0: ling3_gemv_fp4_q8 against the prepared slot (the kernel);
  // with_quant = 1: ling3_gemv, the engine's call (kernel + its quantise).
  auto run = [&](int with_quant, double* us) {
    auto call = [&](const std::uint8_t* W) {
      return with_quant ? ling3_gemv(qtype, W, d_x, d_y, k, n)
                        : ling3_gemv_fp4_q8(qtype, W, LING3_Q8_SLOT_ATTN_NORM, d_y, k, n);
    };
    for (int i = 0; i < 3; ++i) {
      if (call(d_w) != LING3_OK) { CHECK(false, "t warmup rc"); return; }
    }
    CHECK(hipDeviceSynchronize() == hipSuccess, "t warmup sync");
    CHECK(hipEventRecord(ev0) == hipSuccess, "t record0");
    for (int i = 0; i < iters; ++i) {
      if (call(d_w + (std::size_t) (i % nmat) * one) != LING3_OK) { CHECK(false, "t run rc"); return; }
    }
    CHECK(hipEventRecord(ev1) == hipSuccess, "t record1");
    CHECK(hipEventSynchronize(ev1) == hipSuccess, "t ev sync");
    float ms = 0.f;
    CHECK(hipEventElapsedTime(&ms, ev0, ev1) == hipSuccess, "t elapsed");
    *us = 1000.0 * (double) ms / iters;
  };
  double us_slot = 0.0, us_full = 0.0;
  run(0, &us_slot);
  run(1, &us_full);
  if (failures != before) return;
  const double gbs = us_slot > 0.0 ? (double) one / (us_slot * 1e-6) / 1e9 : 0.0;
  std::printf("  TIME %s k=%d n=%d  slot-matvec %.1f us/call (%.1f GB/s over %.2f MB of weights)"
              " | ling3_gemv %.1f us/call | ring %d matrices %.0f MiB, %d iters\n",
              TypeName(qtype), k, n, us_slot, gbs, (double) one / 1048576.0, us_full, nmat,
              (double) w.size() / 1048576.0, iters);
  hipEventDestroy(ev0);
  hipEventDestroy(ev1);
  hipFree(d_w);
  hipFree(d_x);
  hipFree(d_y);
}

// ---------------------------------------------------------------------------
// 6: Q6_K on the Q8_1-integer path (the VL LM head [157184 x 2560] and the 3.2
// attention q projection [4096 x 2560]).
//
// block_q6_K is 210 B per 256 values: ql[128], qh[64], scales[16] int8, d fp16.
// Element g*16+i maps through half = g>>3, piece = (g>>1)&3 and a 16-lane half:
// ql[half*64 + (piece&1)*32 + l] (low nibble when piece < 2, high otherwise),
// qh[half*32 + l] bits piece*2..piece*2+1 for the fifth/sixth bit, and
// scales[half*8 + (g&1) + piece*2] for the sixteen-value sub-block. The recipe
// is ggml's vec_dot_q6_K_q8_1: q = (nib | bits<<4) - 32 as int8, the integer dot
// per 16-value group in int32, then d_w * d_x * sc * dot in fp32.
// ---------------------------------------------------------------------------
std::vector<std::uint8_t> MakeWeightsQ6K(int k, int n) {
  const std::size_t rb = ling3_row_bytes(LING3_Q6_K, k);
  const int nb = k / 256;
  std::vector<std::uint8_t> w(n * rb);
  for (int r = 0; r < n; ++r) {
    std::uint8_t* row = w.data() + (std::size_t) r * rb;
    for (int b = 0; b < nb; ++b) {
      std::uint8_t* blk = row + (std::size_t) b * 210;
      for (int i = 0; i < 128; ++i) blk[i] = (std::uint8_t) (Next() & 0xFF);      // ql
      for (int i = 0; i < 64; ++i) blk[128 + i] = (std::uint8_t) (Next() & 0xFF); // qh
      for (int i = 0; i < 16; ++i) blk[192 + i] = (std::uint8_t) (Next() & 0xFF); // scales
      const std::uint16_t d = RandomScale(0.5f);
      std::memcpy(blk + 208, &d, 2);
    }
  }
  return w;
}

float RefIntegerQ6K(const std::uint8_t* wrow, const std::vector<std::int8_t>& q,
                    const std::vector<float>& d, int k) {
  const int nb = k / 256;
  double s = 0.0;
  for (int b = 0; b < nb; ++b) {
    const std::uint8_t* blk = wrow + (std::size_t) b * 210;
    std::uint16_t dh = 0;
    std::memcpy(&dh, blk + 208, 2);
    const float dw = F32(dh);
    for (int g = 0; g < 16; ++g) {
      const int half = g >> 3;
      const int g8 = g & 7;
      const int piece = g8 >> 1;
      const int l16 = (g8 & 1) * 16;
      const int p = half * 4 + piece;
      const int sc = (int) (std::int8_t) blk[192 + half * 8 + (g8 & 1) + piece * 2];
      int sumi = 0;
      for (int i = 0; i < 16; ++i) {
        const int lane = l16 + i;
        const std::uint8_t qb = blk[half * 64 + (piece & 1) * 32 + lane];
        const int nib = (piece >= 2) ? (int) (qb >> 4) : (int) (qb & 0x0f);
        const int qhb = (int) blk[128 + half * 32 + lane];
        const int qw = (nib | (((qhb >> (piece * 2)) & 3) << 4)) - 32;
        sumi += qw * (int) q[b * 256 + p * 32 + lane];
      }
      const float dx = d[b * 8 + (g >> 1)];
      s += (double) (((dw * dx) * (float) sc) * (float) sumi);
    }
  }
  return (float) s;
}

void RunQ6K(int k, int n) {
  const std::size_t rb = ling3_row_bytes(LING3_Q6_K, k);
  if (rb == 0) return;
  const std::vector<std::uint8_t> w = MakeWeightsQ6K(k, n);
  const std::vector<float> x = MakeActivation(k);
  std::vector<std::int8_t> q;
  std::vector<float> d;
  CpuQuantQ8_1(x, k, &q, &d);

  std::vector<float> ri(n);
  for (int r = 0; r < n; ++r) {
    ri[r] = RefIntegerQ6K(w.data() + (std::size_t) r * rb, q, d, k);
  }
  std::vector<float> wf(k);
  std::vector<float> rf(n);
  for (int r = 0; r < n; ++r) {
    superroc::quant::DequantizeQ6_K(w.data() + (std::size_t) r * rb, wf.data(), k);
    double acc = 0.0;
    for (int i = 0; i < k; ++i) acc += (double) wf[i] * (double) x[i];
    rf[r] = (float) acc;
  }

  std::uint8_t* d_w = nullptr;
  float* d_x = nullptr;
  float* d_y = nullptr;
  float* d_y2 = nullptr;
  const int before = failures;
  CHECK(hipMalloc(&d_w, w.size() + LING3_TAIL_PAD) == hipSuccess, "q6k malloc W");
  CHECK(hipMalloc(&d_x, ((std::size_t) k + LING3_TAIL_PAD) * sizeof(float)) == hipSuccess, "q6k malloc x");
  CHECK(hipMalloc(&d_y, ((std::size_t) n + LING3_TAIL_PAD) * sizeof(float)) == hipSuccess, "q6k malloc y");
  CHECK(hipMalloc(&d_y2, ((std::size_t) n + LING3_TAIL_PAD) * sizeof(float)) == hipSuccess, "q6k malloc y2");
  if (failures != before) return;
  CHECK(hipMemcpy(d_w, w.data(), w.size(), hipMemcpyHostToDevice) == hipSuccess, "q6k H2D W");
  CHECK(hipMemcpy(d_x, x.data(), (std::size_t) k * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "q6k H2D x");

  CHECK(hipMemset(d_y, 0x7f, (std::size_t) n * sizeof(float)) == hipSuccess, "q6k poison y");
  CHECK(ling3_gemv(LING3_Q6_K, d_w, d_x, d_y, k, n) == LING3_OK, "q6k ling3_gemv rc");
  CHECK(hipDeviceSynchronize() == hipSuccess, "q6k gemv sync");
  std::vector<float> y(n);
  CHECK(hipMemcpy(y.data(), d_y, (std::size_t) n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "q6k D2H y");
  const Stats si = Compare(y, ri);
  const Stats sf = Compare(y, rf);
  const int exact_rows = CountExact(y, ri);
  CHECK(si.err_rms < 1e-5, "Q6_K ling3_gemv != CPU integer reference (rms-normalised)");
  CHECK(sf.err_rms < 6e-2, "Q6_K ling3_gemv too far from the CPU float reference (rms-normalised)");

  int q_qs_diff = 0, q_ds_diff = 0;
  {
    std::vector<std::int8_t> gq(k);
    std::vector<float> gd(k / 32);
    CHECK(ling3_q8_peek(LING3_Q8_SLOT_GENERIC, gq.data(), gd.data(), k) == LING3_OK, "q6k q8 peek");
    for (int i = 0; i < k; ++i) if (gq[i] != q[i]) ++q_qs_diff;
    for (int b = 0; b < k / 32; ++b) if (std::memcmp(&gd[b], &d[b], 4) != 0) ++q_ds_diff;
  }

  // Deterministic: a second call on the same weights is byte-identical.
  CHECK(hipMemset(d_y2, 0x7f, (std::size_t) n * sizeof(float)) == hipSuccess, "q6k poison y2");
  CHECK(ling3_gemv(LING3_Q6_K, d_w, d_x, d_y2, k, n) == LING3_OK, "q6k gemv rc 2");
  CHECK(hipDeviceSynchronize() == hipSuccess, "q6k sync 2");
  std::vector<float> y2(n);
  CHECK(hipMemcpy(y2.data(), d_y2, (std::size_t) n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "q6k D2H y2");
  CHECK(std::memcmp(y.data(), y2.data(), (std::size_t) n * sizeof(float)) == 0, "Q6_K GEMV is not deterministic");

  std::printf("  Q6_K k=%d n=%d: int-ref rms-err %.2e max-rel %.2e | exact rows %d/%d | "
              "vs float-dequant rms-err %.2e | gpu qs diff %d, ds diff %d/%d\n",
              k, n, si.err_rms, si.rel_signal, exact_rows, n, sf.err_rms, q_qs_diff,
              q_ds_diff, k / 32);
  hipFree(d_w);
  hipFree(d_x);
  hipFree(d_y);
  hipFree(d_y2);
}

void RunTimingQ6K(int k, int n, int iters) {
  const std::size_t rb = ling3_row_bytes(LING3_Q6_K, k);
  if (rb == 0 || n <= 0 || iters <= 0) return;
  const std::size_t one = (std::size_t) n * rb;
  int nmat = (int) (((96ull << 20) + one - 1) / one);
  if (nmat < 1) nmat = 1;
  if (nmat > 64) nmat = 64;
  const std::vector<std::uint8_t> w = MakeWeightsQ6K(k, nmat * n);
  const std::vector<float> x = MakeActivation(k);
  std::uint8_t* d_w = nullptr;
  float* d_x = nullptr;
  float* d_y = nullptr;
  const int before = failures;
  CHECK(hipMalloc(&d_w, w.size() + LING3_TAIL_PAD) == hipSuccess, "q6kt malloc W");
  CHECK(hipMalloc(&d_x, ((std::size_t) k + LING3_TAIL_PAD) * sizeof(float)) == hipSuccess, "q6kt malloc x");
  CHECK(hipMalloc(&d_y, ((std::size_t) n + LING3_TAIL_PAD) * sizeof(float)) == hipSuccess, "q6kt malloc y");
  if (failures != before) return;
  CHECK(hipMemcpy(d_w, w.data(), w.size(), hipMemcpyHostToDevice) == hipSuccess, "q6kt H2D W");
  CHECK(hipMemcpy(d_x, x.data(), (std::size_t) k * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "q6kt H2D x");
  hipEvent_t ev0 = nullptr, ev1 = nullptr;
  CHECK(hipEventCreate(&ev0) == hipSuccess, "q6kt event0");
  CHECK(hipEventCreate(&ev1) == hipSuccess, "q6kt event1");
  if (failures != before) return;
  for (int i = 0; i < 3; ++i) {
    if (ling3_gemv(LING3_Q6_K, d_w, d_x, d_y, k, n) != LING3_OK) { CHECK(false, "q6kt warmup rc"); return; }
  }
  CHECK(hipDeviceSynchronize() == hipSuccess, "q6kt warmup sync");
  CHECK(hipEventRecord(ev0) == hipSuccess, "q6kt record0");
  for (int i = 0; i < iters; ++i) {
    if (ling3_gemv(LING3_Q6_K, d_w + (std::size_t) (i % nmat) * one, d_x, d_y, k, n) != LING3_OK) {
      CHECK(false, "q6kt run rc");
      return;
    }
  }
  CHECK(hipEventRecord(ev1) == hipSuccess, "q6kt record1");
  CHECK(hipEventSynchronize(ev1) == hipSuccess, "q6kt ev sync");
  float ms = 0.f;
  CHECK(hipEventElapsedTime(&ms, ev0, ev1) == hipSuccess, "q6kt elapsed");
  const double us = 1000.0 * (double) ms / iters;
  const double gbs = us > 0.0 ? (double) one / (us * 1e-6) / 1e9 : 0.0;
  std::printf("  TIME Q6_K k=%d n=%d  ling3_gemv (incl. quantise) %.1f us/call (%.1f GB/s over %.2f MB) "
              "| ring %d matrices %.0f MiB, %d iters\n",
              k, n, us, gbs, (double) one / 1048576.0, nmat, (double) w.size() / 1048576.0, iters);
  hipEventDestroy(ev0);
  hipEventDestroy(ev1);
  hipFree(d_w);
  hipFree(d_x);
  hipFree(d_y);
}

// ---------------------------------------------------------------------------
// 6: the small-m (MTP verify) forms. Row r of an m-row call has to be the m = 1
// call on row r BYTE for byte -- that is the property the speculative verify
// stands on, and the model-level gate then checks end to end. Each
// type is compared through the exact m = 1 entry point the decode step uses
// (ling3_gemv for the matvec, ling3_expert_ffn2 / ling3_dense_ffn_w1_2 for the
// FFN), so this is a memcmp of the two call shapes and nothing else.
// ---------------------------------------------------------------------------
void RunMultiRow(int qtype, int k, int n, int m) {
  if (ling3_row_bytes(qtype, k) == 0 || n <= 0 || m < 1 || m > 4) return;
  const std::vector<std::uint8_t> w =
      qtype == LING3_Q6_K ? MakeWeightsQ6K(k, n) : MakeWeights(qtype, k, n);
  // The activations are DEVICE memory. ling3_gemv and ling3_gemv_m quantise x on
  // the device (k_q8_1_quant reads it), so a host pointer here is a device-side
  // read of memory the GPU has no mapping for: the launch faults (719), the
  // context dies and every later hipMalloc "fails", which is exactly what the
  // first runs showed. RunSmallM in ling3_gemv_q8_test.cpp copies first too.
  std::vector<float> xm((std::size_t) m * (std::size_t) k);
  for (int t = 0; t < m; ++t) {
    const std::vector<float> x = MakeActivation(k);
    std::memcpy(xm.data() + (std::size_t) t * (std::size_t) k, x.data(),
                (std::size_t) k * sizeof(float));
  }
  std::uint8_t* d_w = nullptr;
  float* d_x = nullptr;
  float* d_y1 = nullptr;
  float* d_ym = nullptr;
  const int before = failures;
  // hipGetLastError is not sticky: without reading it here, a fault left pending
  // by an earlier section of the suite would be reported against this function's
  // first call and look like an m-row bug. Read it before this call makes any
  // request of its own; a nonzero value is a failure, not something to ignore.
  const unsigned pending = (unsigned) hipGetLastError();
  std::fprintf(stderr, "MR begin %s k=%d n=%d m=%d pending=%u\n", TypeName(qtype), k, n, m,
               pending);
  CHECK(pending == 0, "an async HIP error was pending before this m-row call");
  CHECK_HIP(hipMalloc(&d_w, w.size() + LING3_TAIL_PAD), "mr malloc W");
  CHECK_HIP(hipMalloc(&d_x, ((std::size_t) m * (std::size_t) k + LING3_TAIL_PAD) * sizeof(float)),
            "mr malloc x");
  CHECK_HIP(hipMalloc(&d_y1, ((std::size_t) n + LING3_TAIL_PAD) * sizeof(float)), "mr malloc y1");
  CHECK_HIP(hipMalloc(&d_ym, ((std::size_t) m * (std::size_t) n + LING3_TAIL_PAD) * sizeof(float)),
            "mr malloc ym");
  if (failures != before) return;
  CHECK_HIP(hipMemcpy(d_w, w.data(), w.size(), hipMemcpyHostToDevice), "mr H2D W");
  CHECK_HIP(hipMemcpy(d_x, xm.data(), xm.size() * sizeof(float), hipMemcpyHostToDevice),
            "mr H2D x");

  std::vector<std::vector<float>> ys((std::size_t) m, std::vector<float>((std::size_t) n));
  for (int t = 0; t < m; ++t) {
    CHECK_RC(ling3_gemv(qtype, d_w, d_x + (std::size_t) t * (std::size_t) k, d_y1, k, n),
             "mr m1 rc");
    CHECK_HIP(hipDeviceSynchronize(), "mr m1 sync");
    CHECK_HIP(hipMemcpy(ys[(std::size_t) t].data(), d_y1, (std::size_t) n * sizeof(float),
                        hipMemcpyDeviceToHost),
              "mr m1 D2H");
  }
  // F32 keeps the float activation (no Q8_1), so its m-row entry takes x itself.
  if (qtype == LING3_F32) {
    CHECK_RC(ling3_gemv_f32_m(reinterpret_cast<const float*>(d_w), d_x, d_ym, k, n, m), "mr m rc");
  } else {
    CHECK_RC(ling3_gemv_m(qtype, d_w, d_x, d_ym, k, n, m), "mr m rc");
  }
  CHECK_HIP(hipDeviceSynchronize(), "mr m sync");
  std::vector<float> ym((std::size_t) m * (std::size_t) n);
  CHECK_HIP(hipMemcpy(ym.data(), d_ym, ym.size() * sizeof(float), hipMemcpyDeviceToHost),
            "mr m D2H");
  int diff = 0, bad_rows = 0;
  for (int t = 0; t < m; ++t) {
    int d = 0;
    for (int r = 0; r < n; ++r) {
      if (ym[(std::size_t) t * (std::size_t) n + (std::size_t) r] != ys[(std::size_t) t][(std::size_t) r]) ++d;
    }
    diff += d;
    bad_rows += (d != 0);
  }
  CHECK(diff == 0, "m-row matvec row differs from the m = 1 call");
  std::printf("  MULTIROW %-4s k=%d n=%d m=%d  differing=%d/%d bytes rows=%d\n", TypeName(qtype),
              k, n, m, diff, m * n * 4, bad_rows);
  hipFree(d_w);
  hipFree(d_x);
  hipFree(d_y1);
  hipFree(d_ym);
}

// The routed expert FFN with a split type, m rows against m single-token calls
// of the host loop (ling3_expert_ffn2), and the shared/dense FFN against
// ling3_dense_ffn_w1_2. n_used = 8 for the routed case (the 3.2 routing) and 1
// for the shared expert.
void RunMultiRowFFN(int qtype, int dqtype, int n_expert, int n_used, int k, int n_ff, int m) {
  const std::size_t rb_k = ling3_row_bytes(qtype, k);
  const std::size_t rb_ff = ling3_row_bytes(dqtype, n_ff);
  if (rb_k == 0 || rb_ff == 0 || m < 1 || m > 4) return;
  // n_used distinct experts cannot be drawn from fewer than n_used of them, and
  // the draw below would spin forever trying. Refuse loudly: a silent skip would
  // show up only as a missing MULTIROW-FFN row.
  if (n_expert <= 0 || n_used <= 0 || n_used > n_expert) {
    CHECK(false, "mrf needs 0 < n_used <= n_expert");
    return;
  }
  const std::vector<std::uint8_t> gate = MakeWeights(qtype, k, n_expert * n_ff);
  const std::vector<std::uint8_t> up = MakeWeights(qtype, k, n_expert * n_ff);
  const std::vector<std::uint8_t> down = MakeWeights(dqtype, n_ff, n_expert * k);
  std::vector<int> ids((std::size_t) m * (std::size_t) n_used);
  std::vector<float> wts((std::size_t) m * (std::size_t) n_used);
  std::vector<float> xm((std::size_t) m * (std::size_t) k);
  for (int t = 0; t < m; ++t) {
    const std::vector<float> x = MakeActivation(k);
    std::memcpy(xm.data() + (std::size_t) t * (std::size_t) k, x.data(),
                (std::size_t) k * sizeof(float));
    for (int s = 0; s < n_used; ++s) {
      // Bounded draw: even with the guard above, a picker that can spin is a
      // hang waiting for a future driver call. With n_expert >= n_used >= s + 1
      // the chance of never drawing a free id in 4096 tries is nil, and the
      // Next() sequence for an accepted id is unchanged.
      int e = -1;
      for (int attempt = 0; attempt < 4096 && e < 0; ++attempt) {
        const int cand = (int) (Next() % (std::uint32_t) n_expert);
        bool clash = false;
        for (int q = 0; q < s; ++q) {
          if (ids[(std::size_t) t * (std::size_t) n_used + (std::size_t) q] == cand) clash = true;
        }
        if (!clash) e = cand;
      }
      if (e < 0) {
        CHECK(false, "mrf could not draw n_used distinct experts");
        return;
      }
      ids[(std::size_t) t * (std::size_t) n_used + (std::size_t) s] = e;
      wts[(std::size_t) t * (std::size_t) n_used + (std::size_t) s] =
          0.05f + 0.2f * (float) Next() / 4294967296.0F;
    }
  }

  std::uint8_t *d_gate = nullptr, *d_up = nullptr, *d_down = nullptr;
  float *d_x = nullptr, *d_y1 = nullptr, *d_ym = nullptr;
  int* d_ids = nullptr;
  float* d_w = nullptr;
  std::fprintf(stderr, "MRF begin %s/%s k=%d n_ff=%d m=%d\n", TypeName(qtype),
               TypeName(dqtype), k, n_ff, m);
  const int before = failures;
  CHECK_HIP(hipMalloc(&d_gate, gate.size() + LING3_TAIL_PAD), "mrf malloc gate");
  CHECK_HIP(hipMalloc(&d_up, up.size() + LING3_TAIL_PAD), "mrf malloc up");
  CHECK_HIP(hipMalloc(&d_down, down.size() + LING3_TAIL_PAD), "mrf malloc down");
  CHECK_HIP(hipMalloc(&d_x, ((std::size_t) m * (std::size_t) k + LING3_TAIL_PAD) * sizeof(float)),
            "mrf malloc x");
  CHECK_HIP(hipMalloc(&d_ids, (std::size_t) m * (std::size_t) n_used * sizeof(int)), "mrf malloc ids");
  CHECK_HIP(hipMalloc(&d_w, (std::size_t) m * (std::size_t) n_used * sizeof(float)), "mrf malloc w");
  CHECK_HIP(hipMalloc(&d_y1, ((std::size_t) k + LING3_TAIL_PAD) * sizeof(float)), "mrf malloc y1");
  CHECK_HIP(hipMalloc(&d_ym, ((std::size_t) m * (std::size_t) k + LING3_TAIL_PAD) * sizeof(float)),
            "mrf malloc ym");
  if (failures != before) return;
  hipMemcpy(d_gate, gate.data(), gate.size(), hipMemcpyHostToDevice);
  hipMemcpy(d_up, up.data(), up.size(), hipMemcpyHostToDevice);
  hipMemcpy(d_down, down.data(), down.size(), hipMemcpyHostToDevice);
  hipMemcpy(d_x, xm.data(), xm.size() * sizeof(float), hipMemcpyHostToDevice);
  hipMemcpy(d_ids, ids.data(), ids.size() * sizeof(int), hipMemcpyHostToDevice);
  hipMemcpy(d_w, wts.data(), wts.size() * sizeof(float), hipMemcpyHostToDevice);

  const float limit = 7.0f;
  // Reference: one token at a time through the host loop, ids/weights on the host.
  std::vector<std::vector<float>> ys((std::size_t) m, std::vector<float>((std::size_t) k));
  for (int t = 0; t < m; ++t) {
    CHECK_RC(ling3_expert_ffn2(qtype, dqtype, d_gate, d_up, d_down,
                               d_x + (std::size_t) t * (std::size_t) k,
                               ids.data() + (std::size_t) t * (std::size_t) n_used,
                               wts.data() + (std::size_t) t * (std::size_t) n_used, 1, n_used,
                               n_expert, k, n_ff, limit, d_y1),
             "mrf host rc");
    std::fprintf(stderr, "  mrf host ref t=%d launched, syncing\n", t);
    CHECK_HIP(hipDeviceSynchronize(), "mrf host sync");
    CHECK_HIP(hipMemcpy(ys[(std::size_t) t].data(), d_y1, (std::size_t) k * sizeof(float),
                        hipMemcpyDeviceToHost),
              "mrf host D2H");
  }
  CHECK_RC(ling3_expert_ffn_m2(qtype, dqtype, d_gate, d_up, d_down, d_x, d_ids, d_w, m,
                               n_used, n_expert, k, n_ff, limit, d_ym),
           "mrf m2 rc");
  // Markers around each blocking call: a hang has to be attributable to one
  // entry point, and a launch that returns does not prove the kernel finished.
  std::fprintf(stderr, "  mrf m2 launched, syncing\n");
  CHECK_HIP(hipDeviceSynchronize(), "mrf m2 sync");
  std::fprintf(stderr, "  mrf m2 synced, checking status\n");
  CHECK_RC(ling3_expert_ffn_m_check(), "mrf m2 status");
  std::vector<float> ym((std::size_t) m * (std::size_t) k);
  CHECK_HIP(hipMemcpy(ym.data(), d_ym, ym.size() * sizeof(float), hipMemcpyDeviceToHost),
            "mrf m2 D2H");
  int diff = 0, bad_rows = 0;
  for (int t = 0; t < m; ++t) {
    const int d = std::memcmp(ym.data() + (std::size_t) t * (std::size_t) k,
                              ys[(std::size_t) t].data(), (std::size_t) k * sizeof(float)) == 0
                      ? 0
                      : 1;
    diff += d;
    bad_rows += d;
  }
  CHECK(diff == 0, "routed m2 FFN row differs from the single-token host loop");
  std::printf("  MULTIROW-FFN %s/%s n_expert=%d n_used=%d k=%d n_ff=%d m=%d  bad_rows=%d\n",
              TypeName(qtype), TypeName(dqtype), n_expert, n_used, k, n_ff, m, bad_rows);

  // The shared / dense form: n_used = 1, id 0, weight 1. The reference is the
  // fused dense entry the step uses where it admits the pair
  // (ling3_dense_ffn_w1_2), else the unfused host loop -- the same fallback
  // rocm_backend's ffn_w1 takes.
  std::vector<int> zero_ids((std::size_t) m, 0);
  std::vector<float> one_wts((std::size_t) m, 1.0f);
  hipMemcpy(d_ids, zero_ids.data(), zero_ids.size() * sizeof(int), hipMemcpyHostToDevice);
  hipMemcpy(d_w, one_wts.data(), one_wts.size() * sizeof(float), hipMemcpyHostToDevice);
  int w1_used = 1;
  for (int t = 0; t < m; ++t) {
    const int w1_rc = ling3_dense_ffn_w1_2(qtype, dqtype, d_gate, d_up, d_down,
                                           d_x + (std::size_t) t * (std::size_t) k, 1, k, n_ff,
                                           limit, d_y1, 0);
    std::fprintf(stderr, "  mrf shared t=%d dense rc=%d\n", t, w1_rc);
    if (w1_rc == LING3_ERR_ARG) {
      w1_used = 0;
      CHECK(ling3_expert_ffn2(qtype, dqtype, d_gate, d_up, d_down,
                              d_x + (std::size_t) t * (std::size_t) k, zero_ids.data(),
                              one_wts.data(), 1, 1, 1, k, n_ff, limit, d_y1) == LING3_OK,
            "mrf shared host rc");
    } else {
      CHECK_RC(w1_rc, "mrf shared w1 rc");
    }
    CHECK_HIP(hipDeviceSynchronize(), "mrf shared sync");
    CHECK_HIP(hipMemcpy(ys[(std::size_t) t].data(), d_y1, (std::size_t) k * sizeof(float),
                        hipMemcpyDeviceToHost),
              "mrf shared D2H");
  }
  CHECK_RC(ling3_expert_ffn_shared_m2(qtype, dqtype, d_gate, d_up, d_down, d_x, d_ids, d_w,
                                      m, 1, 1, k, n_ff, limit, d_ym),
           "mrf shared m2 rc");
  std::fprintf(stderr, "  mrf shared m2 launched, syncing\n");
  CHECK_HIP(hipDeviceSynchronize(), "mrf shared m2 sync");
  std::fprintf(stderr, "  mrf shared m2 synced, checking status\n");
  CHECK_RC(ling3_expert_ffn_m_check(), "mrf shared m2 status");
  CHECK_HIP(hipMemcpy(ym.data(), d_ym, ym.size() * sizeof(float), hipMemcpyDeviceToHost),
            "mrf shared m2 D2H");
  int sdiff = 0;
  for (int t = 0; t < m; ++t) {
    sdiff += std::memcmp(ym.data() + (std::size_t) t * (std::size_t) k,
                         ys[(std::size_t) t].data(), (std::size_t) k * sizeof(float)) == 0
                 ? 0
                 : 1;
  }
  CHECK(sdiff == 0, "shared m2 FFN row differs from the single-token dense form");
  std::printf("  MULTIROW-SHARED %s/%s k=%d n_ff=%d m=%d  bad_rows=%d  ref=%s\n",
              TypeName(qtype), TypeName(dqtype), k, n_ff, m, sdiff,
              w1_used ? "dense_w1" : "host_loop");

  hipFree(d_gate);
  hipFree(d_up);
  hipFree(d_down);
  hipFree(d_x);
  hipFree(d_ids);
  hipFree(d_w);
  hipFree(d_y1);
  hipFree(d_ym);
}

}  // namespace

int main() {
  const int types[4] = {LING3_Q4_0, LING3_Q4_1, LING3_Q5_0, LING3_Q8_0};
  std::printf("== plain quants on the Ling 3 decode path (synthetic rows, every code)\n");
  struct Shape { int k, n; };
  const Shape shapes[] = {
      {32, 1}, {32, 17}, {32, 64}, {64, 5}, {96, 33},
      {2560, 576},     // MLA kv_a_mqa (Q8_0 in the 3.2 MLA layers)
      {2560, 768},     // expert gate/up
      {768, 2560},     // expert down
      {2560, 32},      // MLA gate
      {2560, 1024},
      {2560, 4096},    // KDA attn_k / attn_v (Q8_0 in 35 layers): the decode-critical shape
      {2560, 5120},    // KDA q/k/v/f/g
      {5120, 2560},    // attn_output
      {2560, 6144},    // dense gate/up
      {2560, 8193},    // past LS1_GEMV_WIDE_MAX: the grid-strided form
  };
  for (int qtype : types) {
    for (const Shape& s : shapes) {
      RunShape(qtype, s.k, s.n);
    }
    if (failures != 0) {
      std::printf("FAIL: %d check(s) before the grouped forms; stopping\n", failures);
      return 1;
    }
  }

  std::printf("== grouped expert FFN, split types (3.2: Q4_0 gate/up, Q4_1 down)\n");
  RunGrouped(LING3_Q4_0, LING3_Q4_1, 16, 8, 2560, 768);
  RunGrouped(LING3_Q4_0, LING3_Q4_0, 16, 8, 2560, 768);
  RunGrouped(LING3_Q5_0, LING3_Q5_0, 16, 1, 2560, 768);
  RunGrouped(LING3_Q4_1, LING3_Q4_1, 16, 4, 2560, 768);
  RunGrouped(LING3_Q4_0, LING3_Q4_1, 8, 8, 512, 256);   // the short-row shape
  std::printf("== grouped expert FFN, Q8_0 gate/up/down (the 3.2 shared expert's types)\n");
  RunGrouped(LING3_Q8_0, LING3_Q8_0, 16, 8, 2560, 768);
  RunGrouped(LING3_Q8_0, LING3_Q8_0, 8, 1, 512, 256);
  // The FP4 pair through the same dispatcher is tools/ling3_gemv_q8_test.cpp's.

  // The small-m section is the only one that runs the multi-row kernels. Prove the
  // context is clean going in: a fault left pending by the sections above would
  // otherwise surface as a launch failure on the m = 1 reference call inside
  // RunMultiRow and be misread as an m-row defect. Fail-closed either way.
  {
    const unsigned pre_pending = (unsigned) hipGetLastError();
    std::fprintf(stderr, "PRE-MR pending=%u\n", pre_pending);
    CHECK(pre_pending == 0, "an async HIP error from the earlier sections was still pending");
    CHECK_HIP(hipDeviceSynchronize(), "pre-mr sync");
  }

  std::printf("== small-m (MTP verify) forms: row r of an m-row call vs the m = 1 call, memcmp\n");
  for (int m = 1; m <= 4; ++m) {
    RunMultiRow(LING3_Q4_0, 2560, 4096, m);   // KDA attn_k / attn_v
    RunMultiRow(LING3_Q4_1, 2560, 768, m);    // routed down (expert shape)
    RunMultiRow(LING3_Q5_0, 2560, 576, m);    // MLA kv_a_mqa
    RunMultiRow(LING3_Q8_0, 2560, 4096, m);   // KDA k/v, the decode-critical shape
    RunMultiRow(LING3_Q6_K, 2560, 5120, m);   // KDA q projection
    RunMultiRow(LING3_Q6_K, 2560, 16384, m);  // LM-head-like row count
    RunMultiRow(LING3_Q4_0, 5120, 2560, m);   // attn_output
    RunMultiRow(LING3_Q8_0, 512, 256, m);     // a short row
    RunMultiRow(LING3_F32, 2560, 32, m);      // ssm_beta: the one F32 GEMV weight of the 3.2 file
  }
  for (int m = 2; m <= 4; ++m) {
    // SUPERROC_LING3_MROW_DBG isolates the pair that stalled once
    // (Q8_0/Q8_0, m = 2). A stall ends the run, so the isolating rows go first
    // and split the two kernel families: gate/up under Q8_0 alone (down = the
    // Q4_1 that already passes), then down under Q8_0 alone, then the pair at
    // m = 1. The shared section of each row runs both shared kernels too.
    if (std::getenv("SUPERROC_LING3_MROW_DBG") != nullptr) {
      RunMultiRowFFN(LING3_Q8_0, LING3_Q4_1, 16, 8, 2560, 768, m);  // gate/up = Q8_0
      RunMultiRowFFN(LING3_Q4_1, LING3_Q8_0, 16, 8, 2560, 768, m);  // down = Q8_0
      RunMultiRowFFN(LING3_Q8_0, LING3_Q8_0, 16, 8, 2560, 768, 1);  // the pair, one token
    }
    RunMultiRowFFN(LING3_Q4_0, LING3_Q4_1, 16, 8, 2560, 768, m);  // the 3.2 routed set
    RunMultiRowFFN(LING3_Q8_0, LING3_Q8_0, 16, 8, 2560, 768, m);  // the Q8_0 expert set
    RunMultiRowFFN(LING3_Q5_0, LING3_Q5_0, 16, 8, 512, 256, m);   // short rows (n_expert >= n_used: the id pick needs n_used distinct experts)
  }
  if (failures != 0) {
    std::printf("FAIL: %d check(s) in the small-m forms\n", failures);
    return 1;
  }

  std::printf("== Q8_0 timing over a 96 MiB weight ring (k=2560 n=4096 is the KDA k/v shape)\n");
  RunTiming(LING3_Q8_0, 2560, 4096, 200);
  RunTiming(LING3_Q8_0, 2560, 768, 400);   // shared expert gate/up
  RunTiming(LING3_Q8_0, 768, 2560, 400);   // shared expert down
  RunTiming(LING3_Q8_0, 2560, 576, 400);   // MLA kv_a_mqa

  std::printf("== Q6_K on the Q8_1-integer path (LM head / attn_q)\n");
  RunQ6K(2560, 64);
  RunQ6K(2560, 5120);   // KDA q projection
  RunQ6K(768, 2560);
  RunTimingQ6K(2560, 4096, 60);    // attn_q
  RunTimingQ6K(2560, 16384, 20);   // LM-head-like row count over a 96 MiB ring

  if (failures != 0) {
    std::printf("FAIL: %d check(s)\n", failures);
    return 1;
  }
  std::printf("PASS: Q4_0 / Q4_1 / Q5_0 / Q8_0 / Q6_K match the CPU integer reference, "
              "ling3_gemm_fast / dequant / embedding match the CPU dequant, the grouped FFN with a "
              "Q4_1 down and with Q8_0 matches the host loop and is deterministic, the fused dense "
              "form is bit-exact\n");
  return 0;
}
