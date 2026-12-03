// The two bandwidth forms against today's kernels on the Ling-3.2-air
// decode shapes: byte for byte, and timed cold. 0 differing bytes is the
// gate; the timings tell whether an in-model bench is worth it.
//
//   dense   k_gemv_wide_q8_cta64 vs _bw: the decode row-GEMV shapes
//           (k,n) = (2560,4096) (4096,2560) (2560,6144) (6144,2560) in
//           Q4_0 / Q4_1 / Q5_0 / Q8_0, the whole y compared
//   gateup  ling3_expert_ffn_dev2_x + ling3_shared_ffn_d2 (today's six
//           launches: grouped gate/up, hs quant, routed down, shared gate,
//           shared up+swiglu, shared down) vs ling3_expert_ffn_dev2_xf +
//           ling3_shared_ffn_d2_down (four launches), y compared; the
//           per-call hs/shared_h byte check runs in the model (mode 2)
//
// Timing: one launch after a read-only pass over 256 MB (every on-chip cache
// evicted and nothing left dirty), 11 interleaved reps per form, the median.

#include "ling3_gemv_q8.hpp"
#include "ling3_quant.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

static int g_fail = 0;

#define CHECK(expr)                                                                  \
    do {                                                                             \
        hipError_t _e = (expr);                                                      \
        if (_e != hipSuccess) {                                                      \
            std::fprintf(stderr, "HIP %s: %s\n", #expr, hipGetErrorString(_e));      \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

extern "C" void ling3_dense_fuse_test_pick(int dense_mode, int gateup_mode);

// The ling3_* entry points return LING3_OK (0) or an error code.
#define LRC(expr)                                                                    \
    do {                                                                             \
        int _r = (expr);                                                             \
        if (_r != 0) {                                                               \
            std::fprintf(stderr, "%s: ling3 error %d\n", #expr, _r);                 \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

static void * must(size_t bytes) {
    void * p = nullptr;
    CHECK(hipMalloc(&p, bytes ? bytes : 16));
    CHECK(hipMemset(p, 0, bytes ? bytes : 16));
    return p;
}

static void up(void * dst, const void * src, size_t n) {
    CHECK(hipMemcpy(dst, src, n, hipMemcpyHostToDevice));
}

static uint32_t g_rng = 1;
static uint32_t rnd() {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}
static void fill_u(float * h, size_t n, uint32_t seed, float lo, float hi) {
    g_rng = seed ? seed : 1u;
    for (size_t i = 0; i < n; ++i) {
        const float u = (float) ((rnd() >> 8) & 0xffff) / 65535.0f;
        h[i] = lo + (hi - lo) * u;
    }
}
static void fill_bytes(uint8_t * h, size_t n, uint32_t seed) {
    g_rng = seed ? seed : 1u;
    for (size_t i = 0; i < n; ++i) h[i] = (uint8_t) (rnd() >> 13);
}

// float -> IEEE half bits, round to nearest even (the host has no half type
// here); enough for the sane scales the sections need.
static uint16_t fp16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    const uint32_t man = x & 0x7fffffu;
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        const uint32_t m = man | 0x800000u;
        const uint32_t shift = (uint32_t) (14 - exp);
        uint32_t half = m >> shift;
        if (((m >> (shift - 1)) & 1u) != 0) ++half;   // round to nearest
        return (uint16_t) (sign | half);
    }
    uint32_t half = (uint32_t) exp << 10 | (man >> 13);
    if ((man & 0x1000u) != 0) ++half;                 // round to nearest
    return (uint16_t) (sign | half);
}

static long diff_bytes(const void * a, const void * b, size_t n, const char * name) {
    const unsigned char * x = (const unsigned char *) a;
    const unsigned char * y = (const unsigned char *) b;
    long bad = 0, shown = 0;
    for (size_t i = 0; i < n; ++i) {
        if (x[i] != y[i]) {
            if (shown < 4) {
                const size_t f = i / 4;
                float fa, fb;
                if (f * 4 + 4 <= n) {
                    std::memcpy(&fa, x + f * 4, 4);
                    std::memcpy(&fb, y + f * 4, 4);
                    std::fprintf(stderr, "  %s: byte %zu float %zu: %a vs %a\n", name, i, f, fa, fb);
                } else {
                    std::fprintf(stderr, "  %s: byte %zu: %02x vs %02x\n", name, i, x[i], y[i]);
                }
                ++shown;
            }
            ++bad;
        }
    }
    if (bad != 0) {
        std::fprintf(stderr, "FAIL %s: %ld differing bytes of %zu\n", name, bad, n);
        ++g_fail;
    } else {
        std::fprintf(stderr, "ok %s: 0 differing bytes (%zu)\n", name, n);
    }
    return bad;
}

// ---- the flush and the timer --------------------------------------------------
static float * g_flush = nullptr;
static size_t g_flush_n4 = 0;
static float * g_sink = nullptr;

static __global__ void flush_read(const float4 * p, size_t n4, float * sink) {
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    float acc = 0.f;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 v = p[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 12345.678f) sink[0] = acc;
}

static void flush(hipStream_t stream) {
    if (g_flush == nullptr) {
        g_flush_n4 = (size_t) 256 * 1024 * 1024 / 16;
        g_flush = (float *) must(g_flush_n4 * 16);
        g_sink = (float *) must(16);
    }
    flush_read<<<320, 256, 0, stream>>>((const float4 *) g_flush, g_flush_n4, g_sink);
    CHECK(hipGetLastError());
}

static double time_cold(const std::function<void()> & launch, int reps, hipStream_t stream) {
    std::vector<double> us;
    hipEvent_t a, b;
    CHECK(hipEventCreate(&a));
    CHECK(hipEventCreate(&b));
    for (int r = 0; r < reps; ++r) {
        flush(stream);
        CHECK(hipEventRecord(a, stream));
        launch();
        CHECK(hipEventRecord(b, stream));
        CHECK(hipEventSynchronize(b));
        float m = 0.f;
        CHECK(hipEventElapsedTime(&m, a, b));
        us.push_back((double) m * 1000.0);
    }
    CHECK(hipEventDestroy(a));
    CHECK(hipEventDestroy(b));
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}

// qtype block sizes on the wire: Q4_0 18, Q4_1 20, Q5_0 22, Q8_0 34.
static int form_tsz(int qtype) {
    if (qtype == LING3_Q4_0) return 18;
    if (qtype == LING3_Q4_1) return 20;
    if (qtype == LING3_Q5_0) return 22;
    if (qtype == LING3_Q8_0) return 34;
    return 0;
}
static const char * form_tname(int qtype) {
    if (qtype == LING3_Q4_0) return "Q4_0";
    if (qtype == LING3_Q4_1) return "Q4_1";
    if (qtype == LING3_Q5_0) return "Q5_0";
    if (qtype == LING3_Q8_0) return "Q8_0";
    return "?";
}

// ---- dense -------------------------------------------------------------------
// One decode row-GEMV shape in one plain-quant type: the slot holds the same
// quantised activation for both arms; arm 0 is today's kernel, arm 1 the
// _bw form (ordinary scale loads). Whole-buffer memcmp, then cold medians.
static int run_dense_one(int qtype, int k, int n, hipStream_t stream) {
    const int tsz = form_tsz(qtype);
    const size_t rb = (size_t) (k / 32) * (size_t) tsz;
    const size_t wb = (size_t) n * rb;
    const double mb = wb / 1e6;
    char tag[96];
    std::snprintf(tag, sizeof tag, "dense %s [%d x %d]", form_tname(qtype), n, k);
    std::fprintf(stderr, "== %s, %.2f MB\n", tag, mb);
    std::vector<uint8_t> hw(wb);
    fill_bytes(hw.data(), wb, (uint32_t) (101 + tsz));
    for (size_t b = 0; b < wb / tsz; ++b) {   // sane block scales
        const uint16_t d = fp16_bits(0.001f + 0.01f * ((rnd() >> 8) & 0xffff) / 65535.f);
        std::memcpy(hw.data() + b * tsz, &d, 2);
        if (qtype == LING3_Q4_1) {
            const uint16_t m = fp16_bits(-0.01f + 0.02f * ((rnd() >> 8) & 0xffff) / 65535.f);
            std::memcpy(hw.data() + b * tsz + 2, &m, 2);
        }
    }
    std::vector<float> hx(k), y0(n), y1(n);
    fill_u(hx.data(), hx.size(), 102, -1.0f, 1.0f);
    uint8_t * W = (uint8_t *) must(wb);
    float * x = (float *) must(k * 4);
    float * y = (float *) must((size_t) n * 4);
    up(W, hw.data(), wb);
    up(x, hx.data(), hx.size() * 4);

    LRC(ling3_quant_q8(x, k, 0, stream));
    CHECK(hipStreamSynchronize(stream));

    ling3_dense_fuse_test_pick(0, -1);
    LRC(ling3_gemv_fp4_q8(qtype, W, 0, y, k, n, stream));
    CHECK(hipStreamSynchronize(stream));
    CHECK(hipMemcpy(y0.data(), y, y0.size() * 4, hipMemcpyDeviceToHost));
    ling3_dense_fuse_test_pick(1, -1);
    LRC(ling3_gemv_fp4_q8(qtype, W, 0, y, k, n, stream));
    CHECK(hipStreamSynchronize(stream));
    CHECK(hipMemcpy(y1.data(), y, y1.size() * 4, hipMemcpyDeviceToHost));
    char nm[128];
    std::snprintf(nm, sizeof nm, "%s y base vs bw", tag);
    diff_bytes(y0.data(), y1.data(), y0.size() * 4, nm);
    double mean = 0.0;
    for (float v : y0) mean += std::fabs(v);
    std::fprintf(stderr, "   mean |y| %.5f\n", mean / n);

    // Timed cold: the slot is already filled, so this is the matvec alone.
    std::vector<double> t0, t1;
    for (int pass = 0; pass < 2; ++pass) {
        ling3_dense_fuse_test_pick(0, -1);
        t0.push_back(time_cold([&] { LRC(ling3_gemv_fp4_q8(qtype, W, 0, y, k, n, stream)); }, 11, stream));
        ling3_dense_fuse_test_pick(1, -1);
        t1.push_back(time_cold([&] { LRC(ling3_gemv_fp4_q8(qtype, W, 0, y, k, n, stream)); }, 11, stream));
    }
    std::fprintf(stderr, "DENSE %s us/call (median of 11, two passes): base %.1f / %.1f (%.0f GB/s)"
                 "  bw %.1f / %.1f (%.0f GB/s)\n",
                 tag, t0[0], t0[1], mb * 1e3 / t0[0], t1[0], t1[1], mb * 1e3 / t1[0]);
    ling3_dense_fuse_test_pick(-1, -1);
    hipFree(W); hipFree(x); hipFree(y);
    return g_fail;
}

static int run_dense(hipStream_t stream) {
    int rc = 0;
    rc |= run_dense_one(LING3_Q4_0, 2560, 4096, stream);  // ssm_f / ssm_g
    rc |= run_dense_one(LING3_Q4_0, 4096, 2560, stream);  // attn_output
    rc |= run_dense_one(LING3_Q4_0, 2560, 6144, stream);  // dense gate
    rc |= run_dense_one(LING3_Q4_1, 6144, 2560, stream);  // dense down
    rc |= run_dense_one(LING3_Q8_0, 2560, 4096, stream);  // attn_k / attn_v
    rc |= run_dense_one(LING3_Q5_0, 2560, 768, stream);   // shared-width shape
    return rc;
}

// ---- gateup ------------------------------------------------------------------
// One MoE layer's decode FFN: the routed gate/up (Q4_0, k=2560, n_ff=768,
// n_used=8 of n_expert=16) plus the shared gate/up/down (Q8_0 or Q5_0,
// n_ffs=768). Arm 0 is today's path (grouped gate/up, hs quant, routed
// down, then the shared expert's own three); arm 1 is the production
// on-path (the fused gate/up, the fused tail's quant + zp down, the add on
// the host). y compared whole; the hs/shared_h byte check runs in the
// model (GATEUP_FUSE mode 2).
static int run_gateup_one(int sqtype, hipStream_t stream) {
    const int qtype = LING3_Q4_0, dqtype = LING3_Q4_1;
    const int k = 2560, n_ff = 768, n_ffs = 768, n_used = 8, n_expert = 16;
    const float limit = 50.0f, slimit = 50.0f;
    char tag[96];
    std::snprintf(tag, sizeof tag, "gateup shared-%s", form_tname(sqtype));
    std::fprintf(stderr, "== %s\n", tag);
    const size_t rb_k = (size_t) (k / 32) * 18;
    const size_t rb_ff = (size_t) (n_ff / 32) * 20;
    const size_t srb_k = (size_t) (k / 32) * (size_t) form_tsz(sqtype);
    const size_t wgu = (size_t) n_expert * n_ff * rb_k;
    const double mb_routed = (double) n_used * (2 * n_ff * rb_k + k * rb_ff) / 1e6;
    std::vector<uint8_t> hgate(wgu), hup(wgu);
    fill_bytes(hgate.data(), wgu, 201);
    fill_bytes(hup.data(), hup.size(), 202);
    for (size_t b = 0; b < wgu / 18; ++b) {
        const uint16_t d = fp16_bits(0.001f + 0.01f * ((rnd() >> 8) & 0xffff) / 65535.f);
        std::memcpy(hgate.data() + b * 18, &d, 2);
        std::memcpy(hup.data() + b * 18, &d, 2);
    }
    const size_t wdown = (size_t) n_expert * k * rb_ff;
    std::vector<uint8_t> hdown(wdown);
    fill_bytes(hdown.data(), wdown, 203);
    for (size_t b = 0; b < wdown / 20; ++b) {
        const uint16_t d = fp16_bits(0.001f + 0.01f * ((rnd() >> 8) & 0xffff) / 65535.f);
        std::memcpy(hdown.data() + b * 20, &d, 2);
        const uint16_t m = fp16_bits(-0.01f + 0.02f * ((rnd() >> 8) & 0xffff) / 65535.f);
        std::memcpy(hdown.data() + b * 20 + 2, &m, 2);
    }
    const size_t sgw = (size_t) n_ffs * srb_k;
    std::vector<uint8_t> hsg(sgw), hsu(sgw);
    fill_bytes(hsg.data(), sgw, 204);
    fill_bytes(hsu.data(), hsu.size(), 205);
    for (size_t b = 0; b < sgw / form_tsz(sqtype); ++b) {
        const uint16_t d = fp16_bits(0.001f + 0.01f * ((rnd() >> 8) & 0xffff) / 65535.f);
        std::memcpy(hsg.data() + b * form_tsz(sqtype), &d, 2);
        std::memcpy(hsu.data() + b * form_tsz(sqtype), &d, 2);
    }
    const int sdt = form_tsz(sqtype);   // shared gate/up/down share one type
    const size_t srb_ff = (size_t) (n_ffs / 32) * (size_t) sdt;
    const size_t sdownw = (size_t) k * srb_ff;
    std::vector<uint8_t> hsdown(sdownw);
    fill_bytes(hsdown.data(), sdownw, 206);
    for (size_t b = 0; b < sdownw / sdt; ++b) {
        const uint16_t d = fp16_bits(0.001f + 0.01f * ((rnd() >> 8) & 0xffff) / 65535.f);
        std::memcpy(hsdown.data() + b * sdt, &d, 2);
    }
    std::vector<float> hx(k), hw8(n_used), y0(k), y1(k);
    fill_u(hx.data(), hx.size(), 207, -1.0f, 1.0f);
    float ws = 0.f;
    for (int s = 0; s < n_used; ++s) { hw8[s] = 0.2f + ((rnd() >> 8) & 0xff) / 255.f; ws += hw8[s]; }
    for (int s = 0; s < n_used; ++s) hw8[s] /= ws;
    std::vector<int> hids(n_used);
    for (int s = 0; s < n_used; ++s) hids[s] = s;

    uint8_t * d_gate = (uint8_t *) must(wgu);
    uint8_t * d_up = (uint8_t *) must(wgu);
    uint8_t * d_down = (uint8_t *) must(wdown);
    uint8_t * d_sgate = (uint8_t *) must(sgw);
    uint8_t * d_sup = (uint8_t *) must(sgw);
    uint8_t * d_sdown = (uint8_t *) must(sdownw);
    float * d_x = (float *) must(k * 4);
    int * d_ids = (int *) must(n_used * 4);
    float * d_w = (float *) must(n_used * 4);
    float * d_y = (float *) must((size_t) k * 4);
    up(d_gate, hgate.data(), wgu);
    up(d_up, hup.data(), wgu);
    up(d_down, hdown.data(), wdown);
    up(d_sgate, hsg.data(), sgw);
    up(d_sup, hsu.data(), sgw);
    up(d_sdown, hsdown.data(), sdownw);
    up(d_x, hx.data(), k * 4);
    up(d_ids, hids.data(), n_used * 4);
    up(d_w, hw8.data(), n_used * 4);

    // Arm 0: today's path (grouped gate/up, then the shared three).
    LRC(ling3_expert_ffn_dev2_x(qtype, dqtype, d_gate, d_up, d_down, d_x, d_ids, d_w,
                                 n_used, n_expert, k, n_ff, limit, d_y, 0, stream));
    LRC(ling3_shared_ffn_d2(sqtype, sqtype, d_sgate, d_sup, d_sdown, k, n_ffs,
                             slimit, d_y, d_y, stream));
    CHECK(hipStreamSynchronize(stream));
    CHECK(hipMemcpy(y0.data(), d_y, k * 4, hipMemcpyDeviceToHost));

    // Arm 1: the fused gate/up, the fused tail (quant + zp down, the same
    // kernels ffn_w1's tail runs), and the add -- the production on-path.
    std::vector<float> hf(k);
    float * d_f = (float *) must((size_t) k * 4);
    LRC(ling3_expert_ffn_dev2_xf(qtype, dqtype, d_gate, d_up, d_down, d_x, d_ids, d_w,
                                  n_used, n_expert, k, n_ff, limit, d_y, 0, stream,
                                  sqtype, d_sgate, d_sup, n_ffs, slimit));
    LRC(ling3_shared_fused_tail(sqtype, d_sdown, k, n_ffs, d_f, stream));
    CHECK(hipStreamSynchronize(stream));
    CHECK(hipMemcpy(hf.data(), d_f, k * 4, hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(y1.data(), d_y, k * 4, hipMemcpyDeviceToHost));
    for (int i = 0; i < k; ++i) y1[i] += hf[i];   // k_add's a + b, same order

    char nm[128];
    std::snprintf(nm, sizeof nm, "%s y base vs fused", tag);
    diff_bytes(y0.data(), y1.data(), (size_t) k * 4, nm);
    double mean = 0.0;
    for (float v : y0) mean += std::fabs(v);
    std::fprintf(stderr, "   mean |y| %.5f\n", mean / k);

    // Timed cold: all four launches per arm (quant + gate/up + quant +
    // down + shared down; the slot/buffer state is warm, the weights cold).
    auto arm0 = [&] {
        LRC(ling3_expert_ffn_dev2_x(qtype, dqtype, d_gate, d_up, d_down, d_x, d_ids, d_w,
                                     n_used, n_expert, k, n_ff, limit, d_y, 0, stream));
        LRC(ling3_shared_ffn_d2(sqtype, sqtype, d_sgate, d_sup, d_sdown, k, n_ffs,
                                 slimit, d_y, d_y, stream));
    };
    auto arm1 = [&] {
        LRC(ling3_expert_ffn_dev2_xf(qtype, dqtype, d_gate, d_up, d_down, d_x, d_ids, d_w,
                                      n_used, n_expert, k, n_ff, limit, d_y, 0, stream,
                                      sqtype, d_sgate, d_sup, n_ffs, slimit));
        LRC(ling3_shared_fused_tail(sqtype, d_sdown, k, n_ffs, d_f, stream));
    };
    std::vector<double> t0, t1;
    for (int pass = 0; pass < 2; ++pass) {
        t0.push_back(time_cold(arm0, 11, stream));
        t1.push_back(time_cold(arm1, 11, stream));
    }
    const double mb = mb_routed + (2 * sgw + sdownw) / 1e6;
    std::fprintf(stderr, "GATEUP %s us/call (median of 11, two passes): base %.1f / %.1f (%.0f GB/s)"
                 "  fused %.1f / %.1f (%.0f GB/s)  bytes %.1f MB\n",
                 tag, t0[0], t0[1], mb * 1e3 / t0[0], t1[0], t1[1], mb * 1e3 / t1[0], mb);
    hipFree(d_gate); hipFree(d_up); hipFree(d_down);
    hipFree(d_sgate); hipFree(d_sup); hipFree(d_sdown);
    hipFree(d_x); hipFree(d_ids); hipFree(d_w); hipFree(d_y); hipFree(d_f);
    return g_fail;
}

static int run_gateup(hipStream_t stream) {
    int rc = 0;
    rc |= run_gateup_one(LING3_Q8_0, stream);
    rc |= run_gateup_one(LING3_Q5_0, stream);
    return rc;
}

int main(int argc, char ** argv) {
    const char * which = argc > 1 ? argv[1] : "all";
    hipStream_t stream = nullptr;
    CHECK(hipStreamCreate(&stream));
    int rc = 0;
    if (std::strcmp(which, "all") == 0 || std::strcmp(which, "dense") == 0) rc |= run_dense(stream);
    if (std::strcmp(which, "all") == 0 || std::strcmp(which, "gateup") == 0) rc |= run_gateup(stream);
    std::fprintf(stderr, "%s\n", rc == 0 ? "dense fuse forms: PASS (0 differing bytes everywhere)" : "dense fuse forms: FAIL");
    return rc;
}
