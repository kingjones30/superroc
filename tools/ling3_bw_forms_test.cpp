// The two bandwidth forms against today's kernels on the Ling-3.2-air decode
// shapes: byte for byte, and timed cold. 0 differing bytes is the gate; the
// timings tell which form is worth a bench. (A third form, the delta-rule
// state kernel with its state loads hoisted to kernel entry, was tried and
// withdrawn: not byte-equal and no faster -- its patch and analysis are in
// the lane's work folder; the probes below are what showed the loads are not
// that kernel's cost.)
//
//   head   lvl_gemv_q6k_cta64_q8 vs _bw: [157184 x 2560] Q6_K, 330 MB per
//          call, the full logits row compared
//   down   k_moe_down_weighted_rows vs _bw of depth 1 / 2 / 4 / 8: eight
//          experts of a [64 x 2560 x 768] Q4_1 and Q4_0 stack, 9.83 MB per
//          call, the whole y compared
//   probes read + write patterns for the state traffic at the same shape, to
//          see what the layouts alone reach
//
// Timing: one launch after a read-only pass over 256 MB (every on-chip cache
// evicted and nothing left dirty -- a dirty flush ran its write-backs under
// the timed kernel and inflated every cold number by 40 % once), 11
// interleaved reps per form, the median. The down probes rotate eight
// disjoint expert sets so the 9.83 MB is never what the last call read.

#include "ling3_kda.hpp"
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

using namespace ling3;

static int g_fail = 0;

#define CHECK(expr)                                                                  \
    do {                                                                             \
        hipError_t _e = (expr);                                                      \
        if (_e != hipSuccess) {                                                      \
            std::fprintf(stderr, "HIP %s: %s\n", #expr, hipGetErrorString(_e));      \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

extern "C" void ling3_bw_test_pick(int head_mode, int down_mode, int down_depth);
extern "C" void ling3_bw_test_pick_u(int head_mode, int down_mode, int down_depth, int head_unroll);
extern "C" int ling3_bw_down_rows(int form, int qtype, const void * down, size_t rb_ff,
                                  const int * ids, const float * weights,
                                  const int8_t * hq, const float * hd, float * y,
                                  int n_used, int n_expert, int k, int n_ff, int * rc,
                                  hipStream_t stream);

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

// Diagnostic dump for the host-side hypothesis sweep (no GPU needed there):
// with SUPERROC_LING3_BW_DUMP=<dir> set, the failing sections write their
// exact inputs plus the base and bandwidth outputs there.
static const char * bw_dump_dir() {
    const char * d = getenv("SUPERROC_LING3_BW_DUMP");
    return (d != nullptr && d[0] != '\0') ? d : nullptr;
}
static void bw_write(const char * dir, const char * name, const void * host, size_t bytes) {
    char path[1024];
    std::snprintf(path, sizeof path, "%s/%s.bin", dir, name);
    FILE * f = std::fopen(path, "wb");
    if (f == nullptr) return;
    std::fwrite(host, 1, bytes, f);
    std::fclose(f);
}
static void bw_dump_dev(const char * dir, const char * name, const void * dptr, size_t bytes) {
    std::vector<unsigned char> h(bytes ? bytes : 1);
    if (hipMemcpy(h.data(), dptr, bytes, hipMemcpyDeviceToHost) != hipSuccess) return;
    bw_write(dir, name, h.data(), bytes);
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
// here); enough for the sane scales the probes need.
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

// ---- head --------------------------------------------------------------------
static int run_head(hipStream_t stream) {
    const int k = 2560, n = 157184;
    const size_t rowb = (size_t) (k / 256) * 210;
    const size_t wb = (size_t) n * rowb;
    std::fprintf(stderr, "== head: [%d x %d] Q6_K, %.1f MB\n", n, k, wb / 1e6);
    uint8_t * hw = (uint8_t *) std::malloc(wb);
    std::vector<float> hx(k), y0(n), y1(n);
    if (hw == nullptr) { std::fprintf(stderr, "no host memory\n"); return 1; }
    fill_bytes(hw, wb, 11);
    for (size_t b = 0; b < wb / 210; ++b) {           // sane block scales
        const uint16_t d = fp16_bits(0.002f + 0.01f * ((rnd() >> 8) & 0xffff) / 65535.f);
        std::memcpy(hw + b * 210 + 208, &d, 2);
    }
    fill_u(hx.data(), hx.size(), 12, -1.0f, 1.0f);
    uint8_t * W = (uint8_t *) must(wb);
    float * x = (float *) must(k * 4);
    float * y = (float *) must((size_t) n * 4);
    up(W, hw, wb);
    up(x, hx.data(), hx.size() * 4);
    std::free(hw);

    LRC(ling3_gemv_q6k(LING3_Q6_K, W, x, y, k, n, stream));
    CHECK(hipStreamSynchronize(stream));
    CHECK(hipMemcpy(y0.data(), y, y0.size() * 4, hipMemcpyDeviceToHost));
    for (int u = 0; u < 2; ++u) {
        ling3_bw_test_pick_u(1, 0, 8, u);
        LRC(ling3_gemv_q6k(LING3_Q6_K, W, x, y, k, n, stream));
        CHECK(hipStreamSynchronize(stream));
        CHECK(hipMemcpy(y1.data(), y, y1.size() * 4, hipMemcpyDeviceToHost));
        char nm[64];
        std::snprintf(nm, sizeof nm, "head logits bw form %s", u ? "paired (unroll 2)" : "base loop");
        diff_bytes(y0.data(), y1.data(), y0.size() * 4, nm);
    }
    double mean = 0.0;
    for (float v : y0) mean += std::fabs(v);
    std::fprintf(stderr, "   mean |logit| %.4f (non-trivial sums)\n", mean / n);

    // Timed: the quantiser launch is part of ling3_gemv_q6k; time the matvec
    // through ling3_gemv_slot on the GENERIC slot the first call filled.
    std::vector<double> t0, t1[2];
    for (int pass = 0; pass < 2; ++pass) {
        ling3_bw_test_pick_u(0, 0, 8, 1);
        t0.push_back(time_cold([&] { LRC(ling3_gemv_slot(LING3_Q6_K, W, 0, y, k, n, stream)); }, 11, stream));
        for (int u = 0; u < 2; ++u) {
            ling3_bw_test_pick_u(1, 0, 8, u);
            t1[u].push_back(time_cold([&] { LRC(ling3_gemv_slot(LING3_Q6_K, W, 0, y, k, n, stream)); }, 11, stream));
        }
    }
    const double mb = wb / 1e6;
    std::fprintf(stderr, "HEAD us/call base %.1f / %.1f (%.0f GB/s)  bw base-loop %.1f / %.1f (%.0f GB/s)  bw paired %.1f / %.1f (%.0f GB/s)  bytes %.1f MB\n",
                 t0[0], t0[1], mb * 1e3 / t0[0], t1[0][0], t1[0][1], mb * 1e3 / t1[0][0],
                 t1[1][0], t1[1][1], mb * 1e3 / t1[1][0], mb);
    hipFree(W); hipFree(x); hipFree(y);
    return g_fail;
}

// ---- down --------------------------------------------------------------------
static int run_down_type(int qtype, int tsz, int n_expert, hipStream_t stream) {
    const int k = 2560, n_ff = 768, n_used = 8;
    const int nb = n_ff / 32;
    const size_t rb_ff = (size_t) nb * tsz;
    const size_t wb = (size_t) n_expert * k * rb_ff;
    const int nsets = n_expert / n_used;
    std::fprintf(stderr, "== down: %d experts x [%d x %d], block %d B, %.2f MB per call of 8\n",
                 n_expert, k, n_ff, tsz, (double) n_used * k * rb_ff / 1e6);
    std::vector<uint8_t> hw(wb);
    fill_bytes(hw.data(), wb, 21 + tsz);
    for (size_t b = 0; b < wb / tsz; ++b) {
        const uint16_t d = fp16_bits(0.001f + 0.01f * ((rnd() >> 8) & 0xffff) / 65535.f);
        std::memcpy(hw.data() + b * tsz, &d, 2);
        if (qtype == LING3_Q4_1) {
            const uint16_t m = fp16_bits(-0.01f + 0.02f * ((rnd() >> 8) & 0xffff) / 65535.f);
            std::memcpy(hw.data() + b * tsz + 2, &m, 2);
        }
    }
    std::vector<float> hh((size_t) n_used * n_ff), hw8(n_used), y0(k), y1(k);
    std::vector<int> hids((size_t) nsets * n_used);
    fill_u(hh.data(), hh.size(), 31, -3.0f, 3.0f);
    float ws = 0.f;
    for (int s = 0; s < n_used; ++s) { hw8[s] = 0.2f + ((rnd() >> 8) & 0xff) / 255.f; ws += hw8[s]; }
    for (int s = 0; s < n_used; ++s) hw8[s] /= ws;
    for (int e = 0; e < n_expert; ++e) hids[e] = e;     // nsets disjoint sets in order
    uint8_t * down = (uint8_t *) must(wb);
    float * h = (float *) must(hh.size() * 4);
    float * w = (float *) must(n_used * 4);
    int * ids = (int *) must(hids.size() * 4);
    float * y = (float *) must((size_t) k * 4);
    int * rc = (int *) must(4);
    up(down, hw.data(), wb);
    up(h, hh.data(), hh.size() * 4);
    up(w, hw8.data(), hw8.size() * 4);
    up(ids, hids.data(), hids.size() * 4);
    LRC(ling3_quant_q8(h, n_used * n_ff, 3, stream));
    int8_t * qs = nullptr; float * ds = nullptr;
    LRC(ling3_q8_slot_device(3, n_used * n_ff, &qs, &ds));
    ling3_bw_test_pick(0, 0, 8);
    LRC(ling3_bw_down_rows(0, qtype, down, rb_ff, ids, w, qs, ds, y, n_used, n_expert, k, n_ff, rc, stream));
    CHECK(hipStreamSynchronize(stream));
    CHECK(hipMemcpy(y0.data(), y, k * 4, hipMemcpyDeviceToHost));
    std::vector<float> ybw(y0.size());
    for (int form = 1; form <= 4; ++form) {
        LRC(ling3_bw_down_rows(form, qtype, down, rb_ff, ids, w, qs, ds, y, n_used, n_expert, k, n_ff, rc, stream));
        CHECK(hipStreamSynchronize(stream));
        CHECK(hipMemcpy(y1.data(), y, k * 4, hipMemcpyDeviceToHost));
        if (form == 1) ybw = y1;
        char nm[64];
        std::snprintf(nm, sizeof nm, "down y form %d (D=%d)", form, form == 1 ? 1 : form == 2 ? 2 : form == 3 ? 4 : 8);
        diff_bytes(y0.data(), y1.data(), k * 4, nm);
    }
    if (const char * dd = bw_dump_dir()) {
        char nm[64];
        std::snprintf(nm, sizeof nm, "down-q%d", qtype);
        std::string pfx(nm);
        bw_write(dd, (pfx + "-W.bin").c_str(), hw.data(), wb);
        bw_write(dd, (pfx + "-h.bin").c_str(), hh.data(), hh.size() * 4);
        bw_write(dd, (pfx + "-w.bin").c_str(), hw8.data(), hw8.size() * 4);
        bw_write(dd, (pfx + "-ids.bin").c_str(), hids.data(), hids.size() * 4);
        bw_write(dd, (pfx + "-y0.bin").c_str(), y0.data(), y0.size() * 4);
        bw_write(dd, (pfx + "-ybw.bin").c_str(), ybw.data(), ybw.size() * 4);
        bw_dump_dev(dd, (pfx + "-qs.bin").c_str(), qs, (size_t) n_used * n_ff);
        bw_dump_dev(dd, (pfx + "-ds.bin").c_str(), ds, (size_t) n_used * nb * 4);
        std::fprintf(stderr, "   dumped %s (W %zu MB)\n", pfx.c_str(), wb / 1000000);
    }
    double mean = 0.0;
    for (float v : y0) mean += std::fabs(v);
    std::fprintf(stderr, "   mean |y| %.5f\n", mean / k);

    // Timed cold: rotate the disjoint sets so each call reads new rows.
    int set = 0;
    auto one = [&](int form) {
        LRC(ling3_bw_down_rows(form, qtype, down, rb_ff, ids + set * n_used, w, qs, ds, y, n_used,
                                 n_expert, k, n_ff, rc, stream));
        set = (set + 1) % nsets;
    };
    std::vector<double> t[5];
    for (int pass = 0; pass < 2; ++pass) {
        for (int form = 0; form <= 4; ++form) t[form].push_back(time_cold([&] { one(form); }, 11, stream));
    }
    const double mb = (double) n_used * k * rb_ff / 1e6;
    std::fprintf(stderr, "DOWN q%d us/call (median of 11, two passes):", qtype);
    for (int form = 0; form <= 4; ++form) {
        std::fprintf(stderr, "  %s %.1f / %.1f (%.0f GB/s)", form == 0 ? "base" : (form == 1 ? "D1" : form == 2 ? "D2" : form == 3 ? "D4" : "D8"),
                     t[form][0], t[form][1], mb * 1e3 / t[form][0]);
    }
    std::fprintf(stderr, "\n");
    hipFree(down); hipFree(h); hipFree(w); hipFree(ids); hipFree(y); hipFree(rc);
    return g_fail;
}

// ---- probes: what the layouts alone reach on the same state traffic -----------
// P1: 32 CTAs x 128 threads, a thread per row, 128 floats in flight then
//     written back (kda_k12_fused's pattern).  P2: the same rows split over 4
//     CTAs each (128 CTAs x 128 threads, 32 rows per CTA, 32 threads active).
//     P3: 32 CTAs x 512 threads, coalesced float4 read and write.  P4: 256 CTAs
//     x 128 threads, 16 floats per thread (the reference's shape), coalesced.
static __global__ void probe_p1(float * s, int n_head) {
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    float * srow = s + ((size_t) h * 128 + j) * 128;
    float S[128];
#pragma unroll
    for (int i = 0; i < 128; ++i) S[i] = srow[i];
#pragma unroll
    for (int i = 0; i < 128; ++i) srow[i] = S[i] * 1.0001f + 0.5f;
}
static __global__ void probe_p2(float * s) {
    const int h = blockIdx.x >> 2;
    const int part = blockIdx.x & 3;
    const int j = threadIdx.x;
    if (j >= 32) return;
    float * srow = s + ((size_t) h * 128 + part * 32 + j) * 128;
    float S[128];
#pragma unroll
    for (int i = 0; i < 128; ++i) S[i] = srow[i];
#pragma unroll
    for (int i = 0; i < 128; ++i) srow[i] = S[i] * 1.0001f + 0.5f;
}
static __global__ void probe_p3(float4 * s) {
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < (size_t) 32 * 128 * 32; i += stride) {
        float4 v = s[i];
        v.x = v.x * 1.0001f + 0.5f; v.y = v.y * 1.0001f + 0.5f;
        v.z = v.z * 1.0001f + 0.5f; v.w = v.w * 1.0001f + 0.5f;
        s[i] = v;
    }
}
static __global__ void probe_p4(float * s) {
    // 256 CTAs x 128 threads = 32768 threads x 16 floats = the 2 MB state
    const size_t t = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    float * p = s + t * 16;
    float S[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) S[i] = p[i];
#pragma unroll
    for (int i = 0; i < 16; ++i) p[i] = S[i] * 1.0001f + 0.5f;
}

static int run_probes(hipStream_t stream) {
    const size_t n = (size_t) 32 * 128 * 128;
    float * s = (float *) must(n * 4);
    std::fprintf(stderr, "== probes on the state traffic (%.2f MB read + written), us per launch\n", n * 4 / 1e6);
    double t1 = time_cold([&] { probe_p1<<<32, 128, 0, stream>>>(s, 32); }, 11, stream);
    double t2 = time_cold([&] { probe_p2<<<128, 128, 0, stream>>>(s); }, 11, stream);
    double t3 = time_cold([&] { probe_p3<<<32, 512, 0, stream>>>((float4 *) s); }, 11, stream);
    double t3b = time_cold([&] { probe_p3<<<128, 512, 0, stream>>>((float4 *) s); }, 11, stream);
    double t4 = time_cold([&] { probe_p4<<<256, 128, 0, stream>>>(s); }, 11, stream);
    const double gb = n * 4 * 2.0 / 1e9;
    std::fprintf(stderr, "PROBE P1 32x128 row-per-thread scattered %.1f us (%.0f GB/s)\n", t1, gb * 1e6 / t1);
    std::fprintf(stderr, "PROBE P2 128x128 rows split 4 ways   %.1f us (%.0f GB/s)\n", t2, gb * 1e6 / t2);
    std::fprintf(stderr, "PROBE P3 32x512 coalesced float4      %.1f us (%.0f GB/s)\n", t3, gb * 1e6 / t3);
    std::fprintf(stderr, "PROBE P3b 128x512 coalesced float4    %.1f us (%.0f GB/s)\n", t3b, gb * 1e6 / t3b);
    std::fprintf(stderr, "PROBE P4 256x128 16 floats per thread %.1f us (%.0f GB/s)\n", t4, gb * 1e6 / t4);
    CHECK(hipGetLastError());
    hipFree(s);
    return g_fail;
}

int main(int argc, char ** argv) {
    const char * which = argc > 1 ? argv[1] : "all";
    hipStream_t stream = nullptr;
    CHECK(hipStreamCreate(&stream));
    int rc = 0;
    if (std::strcmp(which, "all") == 0 || std::strcmp(which, "probes") == 0) rc |= run_probes(stream);
    if (std::strcmp(which, "all") == 0 || std::strcmp(which, "head") == 0) rc |= run_head(stream);
    if (std::strcmp(which, "all") == 0 || std::strcmp(which, "down") == 0) {
        rc |= run_down_type(LING3_Q4_1, 20, 64, stream);
        rc |= run_down_type(LING3_Q4_0, 18, 64, stream);
    }
    std::fprintf(stderr, "%s\n", rc == 0 ? "bw forms: PASS (0 differing bytes everywhere)" : "bw forms: FAIL");
    return rc;
}
