// ling3_wmma_types_test.cpp — unit gate for the ggml Q4_0 / Q8_0 / Q5_0 / Q6_K
// / Q4_1 weight types on kernels/ling3_wmma.hip.
// Run on an otherwise idle GPU, like tools/ling3_wmma_test.cpp.
//
// Per type, random weights packed in that format and random activations at
// k = 2560, n = 4096, m = 1 / 16 / 37 / 512 (dense, ling3_wmma_gemm_dense) and
// grouped over 3 experts with uneven counts (37 / 3 / 16 slots):
//   1. WMMA result vs a CPU reference that does the SAME integer recipe as
//      the kernel -- int8 activation codes and scales read back from the
//      quantiser's own tiles, int8 weight codes and per-16 scales decoded on
//      the CPU from the ggml block layout, one int32 sum per 16-element
//      sub-block, (dw * dx) * sum -- accumulated in double.
//      Gate: err/rms = max|dev - ref| / RMS(ref) <= 1e-5 (the kernel adds the
//      160 sub-block terms in float32; that rounding is ~1e-6 of an output).
//      `max rel` is the largest |dev - ref| / |ref| over the outputs with
//      |ref| >= 0.1 RMS, for information.
//   2. the same outputs vs the float-dequant GEMM (ling3_gemv_cpu: dequantised
//      weights x float activations): reported, the int8-activation cost.
//   3. the "not handled" code: Q5_K / F32 are refused with LING3_ERR_TYPE,
//      and so is Q6_K when k % 256 != 0.
// Q4_1's additive minimum adds the recipe's second term, m * (dx * sum(qx)),
// to every 16-element half (its activation tiles' Q8_1 sum sidecar).
// First, ling3_wmma_loader_check: the five loaders on device, every sub-block
// of random blocks, against the scalar decode.
//
// Exit 0 when every gate passes.

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ling3_cpu.hpp"   // ling3_gemv_cpu
#include "ling3_wmma.hpp"

namespace {

int g_fail = 0;

unsigned g_state = 20261129u;
unsigned Rnd() {
    g_state = g_state * 1664525u + 1013904223u;
    return g_state;
}
float Frnd(float lo, float hi) {
    return lo + (hi - lo) * ((float) (Rnd() & 0xffff) / 65535.0f);
}

#define HIPCK(expr)                                                            \
    do {                                                                       \
        hipError_t e_ = (expr);                                                \
        if (e_ != hipSuccess) {                                                \
            std::fprintf(stderr, "HIP %s: %s\n", #expr, hipGetErrorString(e_));\
            std::exit(9);                                                      \
        }                                                                      \
    } while (0)

void *DevAlloc(size_t bytes) {
    void *p = nullptr;
    HIPCK(hipMalloc(&p, bytes + LING3_TAIL_PAD));
    return p;
}

void DevFree(void *p) {
    (void) hipFree(p);
}

const char *TypeName(int qtype) {
    switch (qtype) {
        case LING3_Q4_0:
            return "Q4_0";
        case LING3_Q8_0:
            return "Q8_0";
        case LING3_Q5_0:
            return "Q5_0";
        case LING3_Q6_K:
            return "Q6_K";
        case LING3_Q4_1:
            return "Q4_1";
        default:
            return "?";
    }
}

// fp16 rounding of a float (round to nearest even), for the random scales.
uint16_t F32ToF16(float f) {
    uint32_t w;
    std::memcpy(&w, &f, 4);
    const uint32_t sign = (w >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((w >> 23) & 0xff) - 127 + 15;
    uint32_t man = w & 0x7fffffu;
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);   // inf (NaN loses its payload: fine here)
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;           // below half the smallest subnormal
        man |= 0x800000u;                                 // the implicit 1, now a subnormal
        const int shift = 14 - exp;
        const uint32_t dropped = man & ((1u << shift) - 1u);
        man >>= shift;
        const uint32_t half = 1u << (shift - 1);
        if (dropped > half || (dropped == half && (man & 1u))) ++man;
        return (uint16_t) (sign | man);
    }
    const uint32_t dropped = man & 0x1fffu;
    man >>= 13;
    if (dropped > 0x1000u || (dropped == 0x1000u && (man & 1u))) ++man;
    if (man & 0x20u) { man = 0; ++exp; }                 // carry into the exponent
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | man);
}

void PutF16(uint8_t *p, float f) {
    const uint16_t h = F32ToF16(f);
    p[0] = (uint8_t) (h & 0xff);
    p[1] = (uint8_t) (h >> 8);
}

// --------------------------------------------------------------------------
// random weights in the type's own block layout (ggml block_q4_0 / q8_0 /
// q5_0 / q6_K), n rows of k elements
// --------------------------------------------------------------------------
std::vector<uint8_t> RandomWeights(int qtype, int k, int n) {
    const size_t rb = ling3_row_bytes(qtype, k);
    std::vector<uint8_t> w(rb * (size_t) n);
    const int bsz = ling3_blck_size(qtype);
    const int tsz = ling3_type_size(qtype);
    for (int r = 0; r < n; ++r) {
        uint8_t *row = w.data() + (size_t) r * rb;
        for (int b = 0; b < k / bsz; ++b) {
            uint8_t *blk = row + (size_t) b * tsz;
            if (qtype == LING3_Q4_0) {
                // a positive fp16 scale of a few magnitudes, never 0
                PutF16(blk, Frnd(0.0005f, 0.08f));
                for (int i = 0; i < 16; ++i) blk[2 + i] = (uint8_t) Rnd();
            } else if (qtype == LING3_Q8_0) {
                PutF16(blk, Frnd(0.0005f, 0.08f));
                for (int i = 0; i < 32; ++i) blk[2 + i] = (uint8_t) Rnd();
            } else if (qtype == LING3_Q5_0) {
                PutF16(blk, Frnd(0.0005f, 0.08f));
                for (int i = 0; i < 4; ++i) blk[2 + i] = (uint8_t) Rnd();
                for (int i = 0; i < 16; ++i) blk[6 + i] = (uint8_t) Rnd();
            } else if (qtype == LING3_Q4_1) {
                PutF16(blk, Frnd(0.0005f, 0.08f));        // d
                PutF16(blk + 2, Frnd(-0.05f, 0.05f));     // m, either sign
                for (int i = 0; i < 16; ++i) blk[4 + i] = (uint8_t) Rnd();
            } else {  // Q6_K: ql | qh | scales | d (d at 208)
                for (int i = 0; i < 128; ++i) blk[i] = (uint8_t) Rnd();          // ql
                for (int i = 0; i < 64; ++i) blk[128 + i] = (uint8_t) Rnd();     // qh
                for (int i = 0; i < 16; ++i) {                                   // scales
                    const int s = (int) (Rnd() % 256) - 128;
                    blk[192 + i] = (uint8_t) (s == 0 ? 1 : s);                   // never 0
                }
                PutF16(blk + 208, Frnd(0.0005f, 0.08f));                         // d
            }
        }
    }
    return w;
}

// --------------------------------------------------------------------------
// CPU transcription of one 16-element sub-block: the int8 codes and the one
// scale, straight from the ggml layouts (dequantize_row_q4_0 / q8_0 / q5_0 /
// q6_K / q4_1). `sub16` indexes 16-element sub-blocks of the row, like the
// loaders. Q4_1 also hands back its additive m through dm (may be null).
// --------------------------------------------------------------------------
float WCodes(int qtype, const uint8_t *row, int sub16, int8_t *codes,
             float *dm = nullptr) {
    if (qtype == LING3_Q4_0) {
        const uint8_t *blk = row + (size_t) (sub16 >> 1) * 18u;
        const int half = sub16 & 1;
        for (int j = 0; j < 16; ++j) {
            const int nib = half ? (blk[2 + j] >> 4) : (blk[2 + j] & 0xf);
            codes[j] = (int8_t) (nib - 8);
        }
        return ling3_fp16_to_fp32((uint16_t) (blk[0] | (blk[1] << 8)));
    }
    if (qtype == LING3_Q8_0) {
        const uint8_t *blk = row + (size_t) (sub16 >> 1) * 34u;
        std::memcpy(codes, blk + 2 + (sub16 & 1) * 16, 16);
        return ling3_fp16_to_fp32((uint16_t) (blk[0] | (blk[1] << 8)));
    }
    if (qtype == LING3_Q5_0) {
        const uint8_t *blk = row + (size_t) (sub16 >> 1) * 22u;
        const int half = sub16 & 1;
        uint32_t qh;
        std::memcpy(&qh, blk + 2, 4);
        for (int j = 0; j < 16; ++j) {
            const int nib = half ? (blk[6 + j] >> 4) : (blk[6 + j] & 0xf);
            const int bit = (qh >> (16 * half + j)) & 1;
            codes[j] = (int8_t) ((nib | (bit << 4)) - 16);
        }
        return ling3_fp16_to_fp32((uint16_t) (blk[0] | (blk[1] << 8)));
    }
    if (qtype == LING3_Q4_1) {
        const uint8_t *blk = row + (size_t) (sub16 >> 1) * 20u;
        const int half = sub16 & 1;
        for (int j = 0; j < 16; ++j) {
            const int nib = half ? (blk[4 + j] >> 4) : (blk[4 + j] & 0xf);
            codes[j] = (int8_t) nib;
        }
        if (dm != nullptr) {
            *dm = ling3_fp16_to_fp32((uint16_t) (blk[2] | (blk[3] << 8)));
        }
        return ling3_fp16_to_fp32((uint16_t) (blk[0] | (blk[1] << 8)));
    }
    // Q6_K
    const uint8_t *blk = row + (size_t) (sub16 >> 4) * 210u;
    const int sb = sub16 & 15;
    const int half = sb >> 3;
    const int piece = (sb >> 1) & 3;
    const int is = sb & 1;
    for (int j = 0; j < 16; ++j) {
        const int l = is * 16 + j;
        const uint8_t byte = blk[half * 64 + l + ((piece & 1) ? 32 : 0)];
        const int nib = (piece >= 2) ? (byte >> 4) : (byte & 0xf);
        const int hbits = (blk[128 + half * 32 + l] >> (piece * 2)) & 3;
        codes[j] = (int8_t) ((nib | (hbits << 4)) - 32);
    }
    const float d = ling3_fp16_to_fp32((uint16_t) (blk[208] | (blk[209] << 8)));
    return d * (float) (int8_t) blk[192 + half * 8 + piece * 2 + is];
}

// --------------------------------------------------------------------------
// activation tile reader: the quantiser's LING3_WMMA_ACT_TILE_BYTES (704) tiles
//   [b0: 16 tokens x 16 bytes][b1: same, k-half 1][16 fp32 token scales]
//   [32 fp32 per-16 Q8_1 sums, token * 2 + half]
// tile t, 32-block blk: codes at tile_base + blk*704, scale at +512 + lane*4
// --------------------------------------------------------------------------
struct Q8Tiles {
    const uint8_t *base;
    int num_blocks;
    // codes of tile `t`, lane `lane`, 32-block `blk`: 32 int8
    void Codes(int t, int lane, int blk, int8_t *out) const {
        const uint8_t *tile = base + ((size_t) t * (size_t) num_blocks + (size_t) blk) * LING3_WMMA_ACT_TILE_BYTES;
        for (int half = 0; half < 2; ++half) {
            std::memcpy(out + half * 16, tile + (size_t) half * 256 + (size_t) lane * 16, 16);
        }
    }
    float Scale(int t, int lane, int blk) const {
        float d;
        std::memcpy(&d, base + ((size_t) t * (size_t) num_blocks + (size_t) blk) * LING3_WMMA_ACT_TILE_BYTES + 512u +
                           (size_t) lane * 4u, 4);
        return d;
    }
};

// the kernel's integer recipe in double: sum over 32-blocks of
// (dw0 * dx) * sum16(qw0 * qx0) + (dw1 * dx) * sum16(qw1 * qx1), plus, for
// Q4_1, m(half) * (dx * sum16(qx)) -- the tile's Q8_1 sum sidecar.
double RecipeDot(int qtype, const uint8_t *wrow, const Q8Tiles &tiles, int t, int lane,
                 int k) {
    int8_t qw[16];
    int8_t qx[32];
    double acc = 0.0;
    for (int blk = 0; blk < k / 32; ++blk) {
        tiles.Codes(t, lane, blk, qx);
        const double dx = tiles.Scale(t, lane, blk);
        for (int half = 0; half < 2; ++half) {
            float dm = 0.f;
            const double dw = WCodes(qtype, wrow, blk * 2 + half, qw, &dm);
            long long c = 0;
            long long s = 0;
            for (int j = 0; j < 16; ++j) {
                c += (long long) qw[j] * (long long) qx[half * 16 + j];
                s += (long long) qx[half * 16 + j];
            }
            acc += (dw * dx) * (double) c;
            if (qtype == LING3_Q4_1) acc += (double) dm * (dx * (double) s);
        }
    }
    return acc;
}

// --------------------------------------------------------------------------
// report: err/rms = max|dev - ref| / RMS(ref) (the gate when tol >= 0) and
// max rel over the outputs with |ref| >= 0.1 RMS (information)
// --------------------------------------------------------------------------
void Report(const char *tag, const char *sub, const std::vector<double> &ref,
            const std::vector<double> &dev, double tol, const char *what) {
    double maxabs = 0, rms = 0, maxrel = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i];
        const double d = std::fabs(r - dev[i]);
        if (d > maxabs) maxabs = d;
        rms += r * r;
    }
    rms = std::sqrt(rms / (double) ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i];
        if (std::fabs(r) >= 0.1 * rms) {
            const double rel = std::fabs(r - dev[i]) / std::fabs(r);
            if (rel > maxrel) maxrel = rel;
        }
    }
    const double rel = maxabs / (rms > 1e-30 ? rms : 1e-30);
    const bool gated = tol >= 0.0;
    const bool ok = rel <= tol;
    std::printf("%s %-4s %-26s %s max_abs=%.3e rms=%.3e err/rms=%.2e max_rel=%.2e%s\n",
                tag, what, sub, !gated ? "info" : ok ? "PASS" : "FAIL", maxabs, rms, rel,
                maxrel, (gated && !ok) ? " (over tolerance)" : "");
    if (gated && !ok) ++g_fail;
}

// 64-bit FNV-1a over the raw output bytes. A loader change must keep every
// output byte identical; the error statistics cannot show that (two last-bit
// differences inside a 1e-6 budget read the same at %.2e), so each GEMM case
// prints this digest and the gate compares it between builds.
std::uint64_t Digest(const std::vector<float> &v) {
    std::uint64_t h = 1469598103934665603ull;
    const unsigned char *p = reinterpret_cast<const unsigned char *>(v.data());
    const std::size_t n = v.size() * sizeof(float);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// --------------------------------------------------------------------------
// dense: y[t*n + r] = recipe(W[r], x[t]), m in {1, 16, 37, 512}
// --------------------------------------------------------------------------
void TestDense(int qtype, int k, int n, int m) {
    const size_t rb = ling3_row_bytes(qtype, k);
    const int nblk = k / 32;
    std::vector<uint8_t> w = RandomWeights(qtype, k, n);
    std::vector<float> x((size_t) m * k);
    for (auto &v : x) v = Frnd(-1.5f, 1.5f);
    std::vector<float> ydev((size_t) m * n, -777.f), yf32((size_t) m * n);
    std::vector<uint8_t> tiles((size_t) ((m + 15) / 16) * nblk * LING3_WMMA_ACT_TILE_BYTES);

    void *dw = DevAlloc(w.size());
    void *dx = DevAlloc(x.size() * sizeof(float));
    void *dq = DevAlloc(tiles.size());
    void *dy = DevAlloc(ydev.size() * sizeof(float));
    HIPCK(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
    int rc = ling3_wmma_quant((const float *) dx, nullptr, nullptr, dq, m, k);
    if (rc == LING3_OK) {
        rc = ling3_wmma_gemm_dense(qtype, dw, dq, (float *) dy, k, n, m);
    }
    HIPCK(hipDeviceSynchronize());
    HIPCK(hipMemcpy(ydev.data(), dy, ydev.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIPCK(hipMemcpy(tiles.data(), dq, tiles.size(), hipMemcpyDeviceToHost));
    char sub[64];
    std::snprintf(sub, sizeof sub, "k=%d n=%d m=%d", k, n, m);
    if (rc != LING3_OK) {
        std::printf("DENSE %-4s %-26s FAIL rc=%d\n", TypeName(qtype), sub, rc);
        ++g_fail;
    } else {
        const Q8Tiles tiles_ro{tiles.data(), nblk};
        std::vector<double> yref((size_t) m * n);
        std::vector<float> srow(n);
        for (int t = 0; t < m; ++t) {
            for (int r = 0; r < n; ++r) {
                yref[(size_t) t * n + r] = RecipeDot(qtype, w.data() + (size_t) r * rb,
                                                     tiles_ro, t >> 4, t & 15, k);
            }
            // float-dequant GEMM: dequantised weights x float activations
            const int rc32 = ling3_gemv_cpu(qtype, w.data(), x.data() + (size_t) t * k,
                                            srow.data(), k, n);
            if (rc32 != LING3_OK) {
                std::printf("DENSE %-4s F32 oracle rc=%d\n", TypeName(qtype), rc32);
                ++g_fail;
                return;
            }
            for (int r = 0; r < n; ++r) yf32[(size_t) t * n + r] = srow[r];
        }
        std::vector<double> ydevd(ydev.begin(), ydev.end());
        Report("DENSE", sub, yref, ydevd, 1e-5, TypeName(qtype));
        std::printf("DIGEST DENSE %-4s %-26s %016llx\n", TypeName(qtype), sub,
                    (unsigned long long) Digest(ydev));
        std::vector<double> yf32d(yf32.begin(), yf32.end());
        Report("Q-COST", sub, yf32d, ydevd, -1.0, TypeName(qtype));
    }
    DevFree(dw); DevFree(dx); DevFree(dq); DevFree(dy);
}

// --------------------------------------------------------------------------
// grouped: 3 experts with uneven counts; slot j carries token slot_tok[j],
// scale slot_w[j], expert of its group; y[j*n + r] = slot_w[j] * recipe
// --------------------------------------------------------------------------
void TestGrouped(int qtype, int k, int n, const std::vector<int> &cnts, int n_tokens) {
    const size_t rb = ling3_row_bytes(qtype, k);
    const int nblk = k / 32;
    const int n_expert = (int) cnts.size();
    const size_t e_stride = (size_t) n * rb;
    std::vector<uint8_t> w(e_stride * (size_t) n_expert);
    for (int e = 0; e < n_expert; ++e) {
        std::vector<uint8_t> we = RandomWeights(qtype, k, n);
        std::memcpy(w.data() + (size_t) e * e_stride, we.data(), e_stride);
    }
    std::vector<float> x((size_t) n_tokens * k);
    for (auto &v : x) v = Frnd(-1.5f, 1.5f);

    std::vector<int> grp_off, grp_cnt, slot_tok, slot_dest, slot_expert;
    std::vector<float> slot_w;
    std::vector<int> zp(n_expert + 1, 0);
    int slots = 0, tacc = 0;
    for (int e = 0; e < n_expert; ++e) {
        grp_off.push_back(slots);
        grp_cnt.push_back(cnts[e]);
        zp[e] = tacc;
        tacc += (cnts[e] + 15) / 16;
        for (int c = 0; c < cnts[e]; ++c) {
            slot_tok.push_back((int) (Rnd() % (unsigned) n_tokens));
            slot_w.push_back(Frnd(0.05f, 0.95f));
            slot_dest.push_back(((zp[e] + (c >> 4)) << 4) | (c & 15));
            slot_expert.push_back(e);
        }
        slots += cnts[e];
    }
    zp[n_expert] = tacc;
    std::vector<int> grp_e;
    for (int e = 0; e < n_expert; ++e) grp_e.push_back(e);

    std::vector<float> ydev((size_t) slots * n, -777.f), yf32((size_t) slots * n);
    std::vector<uint8_t> tiles((size_t) tacc * nblk * LING3_WMMA_ACT_TILE_BYTES);
    void *dw = DevAlloc(w.size());
    void *dx = DevAlloc(x.size() * sizeof(float));
    void *dst = DevAlloc(slot_tok.size() * sizeof(int));
    void *dsd = DevAlloc(slot_dest.size() * sizeof(int));
    void *dge = DevAlloc(grp_e.size() * sizeof(int));
    void *dgo = DevAlloc(grp_off.size() * sizeof(int));
    void *dgc = DevAlloc(grp_cnt.size() * sizeof(int));
    void *dzp = DevAlloc(zp.size() * sizeof(int));
    void *dsw = DevAlloc(slot_w.size() * sizeof(float));
    void *dq = DevAlloc(tiles.size());
    void *dy = DevAlloc(ydev.size() * sizeof(float));
    HIPCK(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dst, slot_tok.data(), slot_tok.size() * sizeof(int), hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dsd, slot_dest.data(), slot_dest.size() * sizeof(int), hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dge, grp_e.data(), grp_e.size() * sizeof(int), hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dgo, grp_off.data(), grp_off.size() * sizeof(int), hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dgc, grp_cnt.data(), grp_cnt.size() * sizeof(int), hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dzp, zp.data(), zp.size() * sizeof(int), hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dsw, slot_w.data(), slot_w.size() * sizeof(float), hipMemcpyHostToDevice));
    int rc = ling3_wmma_quant((const float *) dx, (const int *) dst, (const int *) dsd, dq,
                              slots, k);
    if (rc == LING3_OK) {
        rc = ling3_wmma_gemm_grp(qtype, dw, e_stride, (const int *) dge, (const int *) dgo,
                                 (const int *) dgc, (const int *) dzp, n_expert, tacc, dq,
                                 (float *) dy, (const float *) dsw, k, n);
    }
    HIPCK(hipDeviceSynchronize());
    HIPCK(hipMemcpy(ydev.data(), dy, ydev.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIPCK(hipMemcpy(tiles.data(), dq, tiles.size(), hipMemcpyDeviceToHost));
    char sub[64];
    std::snprintf(sub, sizeof sub, "k=%d n=%d g=%d slots=%d", k, n, n_expert, slots);
    if (rc != LING3_OK) {
        std::printf("GROUP %-4s %-26s FAIL rc=%d\n", TypeName(qtype), sub, rc);
        ++g_fail;
    } else {
        const Q8Tiles tiles_ro{tiles.data(), nblk};
        std::vector<double> yref((size_t) slots * n);
        std::vector<float> srow(n);
        for (int j = 0; j < slots; ++j) {
            const uint8_t *wrow = w.data() + (size_t) slot_expert[j] * e_stride;
            for (int r = 0; r < n; ++r) {
                yref[(size_t) j * n + r] =
                    (double) slot_w[j] * RecipeDot(qtype, wrow + (size_t) r * rb, tiles_ro,
                                                   slot_dest[j] >> 4, slot_dest[j] & 15, k);
            }
            const int rc32 = ling3_gemv_cpu(qtype, wrow, x.data() + (size_t) slot_tok[j] * k,
                                            srow.data(), k, n);
            if (rc32 != LING3_OK) {
                std::printf("GROUP %-4s F32 oracle rc=%d\n", TypeName(qtype), rc32);
                ++g_fail;
                return;
            }
            for (int r = 0; r < n; ++r) yf32[(size_t) j * n + r] = slot_w[j] * srow[r];
        }
        std::vector<double> ydevd(ydev.begin(), ydev.end());
        Report("GROUP", sub, yref, ydevd, 1e-5, TypeName(qtype));
        std::printf("DIGEST GROUP %-4s %-26s %016llx\n", TypeName(qtype), sub,
                    (unsigned long long) Digest(ydev));
        std::vector<double> yf32d(yf32.begin(), yf32.end());
        Report("Q-COST", sub, yf32d, ydevd, -1.0, TypeName(qtype));
    }
    DevFree(dw); DevFree(dx); DevFree(dst); DevFree(dsd); DevFree(dge); DevFree(dgo);
    DevFree(dgc); DevFree(dzp); DevFree(dsw); DevFree(dq); DevFree(dy);
}

// --------------------------------------------------------------------------
// the "not handled" code: types the path does not decode, and Q6_K with
// k % 256 != 0, return LING3_ERR_TYPE before touching the device
// --------------------------------------------------------------------------
void TestNotHandled() {
    const int k = 224;   // 7 x 32, not a multiple of 256
    const int n = 128, m = 64;
    const int bad_types[] = {LING3_Q5_K, LING3_F32};
    void *dq = DevAlloc((size_t) ((m + 15) / 16) * (k / 32) * LING3_WMMA_ACT_TILE_BYTES);
    void *dy = DevAlloc((size_t) m * n * sizeof(float));
    int bad = 0;
    for (int t : bad_types) {
        const int rc = ling3_wmma_gemm_dense(t, dq, dq, (float *) dy, k, n, m);
        const bool ok = rc == LING3_ERR_TYPE;
        if (!ok) ++bad;
        std::printf("NOT-HANDLED dense type=%d k=%d rc=%d %s\n", t, k, rc,
                    ok ? "PASS" : "FAIL");
    }
    const int rc6 = ling3_wmma_gemm_dense(LING3_Q6_K, dq, dq, (float *) dy, k, n, m);
    const bool ok6 = rc6 == LING3_ERR_TYPE;
    if (!ok6) ++bad;
    std::printf("NOT-HANDLED dense Q6_K k=%d rc=%d %s\n", k, rc6, ok6 ? "PASS" : "FAIL");
    const int rc6g = ling3_wmma_gemm_grp(LING3_Q6_K, dq, 0, (const int *) dq,
                                         (const int *) dq, (const int *) dq,
                                         (const int *) dq, 1, 1, dq, (float *) dy, nullptr,
                                         k, n);
    const bool ok6g = rc6g == LING3_ERR_TYPE;
    if (!ok6g) ++bad;
    std::printf("NOT-HANDLED group Q6_K k=%d rc=%d %s\n", k, rc6g, ok6g ? "PASS" : "FAIL");
    if (bad != 0) ++g_fail;
    DevFree(dq); DevFree(dy);
}

}  // namespace

int main(int argc, char **argv) {
    // the loaders themselves, on device, against the scalar decode
    const int mismatches = ling3_wmma_loader_check();
    std::printf("LOADER-CHECK mismatches=%d %s\n", mismatches,
                mismatches == 0 ? "PASS" : "FAIL");
    if (mismatches != 0) ++g_fail;
    if (argc > 1 && std::strcmp(argv[1], "--loader-only") == 0) {  // the GEMM cases take minutes on the CPU
        std::printf("%s fail=%d\n", g_fail == 0 ? "ALL PASS" : "FAILURES", g_fail);
        return g_fail == 0 ? 0 : 1;
    }
    const int types[] = {LING3_Q4_0, LING3_Q8_0, LING3_Q5_0, LING3_Q6_K,
                         LING3_Q4_1};
    for (int qtype : types) {
        for (int m : {1, 16, 37, 512}) {
            TestDense(qtype, 2560, 4096, m);
        }
        TestGrouped(qtype, 2560, 4096, {37, 3, 16}, 37);
    }
    TestNotHandled();
    std::printf("%s fail=%d\n", g_fail == 0 ? "ALL PASS" : "FAILURES", g_fail);
    return g_fail == 0 ? 0 : 1;
}
