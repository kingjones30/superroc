// ling3_moe_wmma_bench.cpp -- microbench of the grouped expert W8A8 WMMA GEMM
// (ls3w::k_wmma_grp) on a REAL routing.
//
// Input: the GROUPS records ForwardBatch appended with
// LING3_MOE_DUMP_GROUPS=<file> (rocm_backend.cpp), one per (MoE layer, chunk):
// the device grouping the expert GEMM consumed -- expert ids, slot offsets,
// counts and the 16-token tile prefix, plus the layer's k / n / weight types.
// The bench rebuilds exactly that call:
//   * weights: 512 experts x n rows x k in the type's own block layout, random
//     codes with finite scales (values do not enter the kernel's timing; the
//     byte layout does), expert_stride = n * row_bytes like the backend;
//   * activations: slots (= tokens * top-k) rows of k random floats,
//     quantised by ling3_wmma_quant into the group-local tile layout
//     (dest = the grouping's slot_dest: 16-token tile zp[g] + c/16, lane c%16
//     for local slot c);
//   * the call: ling3_wmma_gemm_grp_tile at <64, 16, BK>, which is the
//     production instantiation ling3_wmma_gemm_grp launches (checked once
//     below: same output bytes as the production launcher), or another
//     <BM, BN> for the tile sweep (this target compiles ling3_wmma.hip with
//     -DLING3_WMMA_TILE_SWEEP; BN > 16 replays on a grouping padded to whole
//     BN tiles, the layout the kernel's grouped mapping defines).
//
// Reports, per (record, part, type, tile): ms/call (mean over `iters` after
// `warm` warm-ups, and the min), TF/s = 2 * slots * k * n / t (useful
// FLOPs), the weight bytes one call reads (grid.y * row_tiles * BM *
// row_bytes(k): every block reads its BM rows whole) and the GB/s that
// implies, and the instantiation's blocks/CU and LDS per block from the
// runtime occupancy API (ling3_wmma_grp_probe). SUMMARY lines add the
// selected records up: the part's kernel time for the pass at that type and
// tile. STATS lines give each record's tokens-per-expert distribution.
//
//   superroc_ling3_moe_wmma_bench <groups-file> <select> [key=value ...]
//     select: record=<i> | layer=<li> | all
//     types=q4_0,fp4   weight types (q4_0 q4_1 q5_0 q8_0 q6_k fp4 q4_0l16), or
//                      `record` = the record's own type for that part
//                      (q4_0l16 = the bench-only Q4_0 whose fp16 d is one
//                      16-bit load; the other ggml types run the production
//                      launcher at the production tile <64, 16, bk>)
//     parts=gate       the record's GEMMs to replay: gate,up,down
//     bk=4             BK 2 | 4 | 8 (LING3_MOE_V2's three)
//     bm=64 bn=16      tile (bn 32/64 and bm 32/128 through the sweep entry;
//                      bm=all / bn=all sweep the whole set)
//     iters=20 warm=3  timed / warm-up calls per measurement
//     probe=1          print the occupancy table for types x bm x bn x bk
//                      and exit
//   LING3_MOE_V2 is ignored: every launch names its bk.
// Exit 0 ok, 2 bad args / file, 3 a HIP or launcher error.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <map>
#include <string>
#include <vector>

#include "ling3_wmma.hpp"

// Bench-only entry points of kernels/ling3_wmma.hip (defined when that file
// is compiled with -DLING3_WMMA_TILE_SWEEP, which only this target does).
extern "C" {
int ling3_wmma_gemm_grp_tile(int bm, int bn, int bk, int qtype, const void* W,
                             size_t expert_stride, const int* grp_expert,
                             const int* grp_off, const int* grp_cnt,
                             const int* grp_zp, int n_groups, int total_tiles,
                             const void* q8_x, float* y, const float* y_scale,
                             int k, int n);
// out[0] blocks/CU, [1] LDS bytes per block, [2] VGPRs, [3] spill bytes,
// [4] max threads per block.
int ling3_wmma_grp_probe(int bm, int bn, int bk, int qtype, int* out);
}

namespace {

int g_fail = 0;

#define HIPCK(expr)                                                            \
    do {                                                                       \
        hipError_t e_ = (expr);                                                \
        if (e_ != hipSuccess) {                                                \
            std::fprintf(stderr, "HIP %s: %s\n", #expr, hipGetErrorString(e_));\
            std::exit(3);                                                      \
        }                                                                      \
    } while (0)

struct DevBuf {
    void* p = nullptr;
    size_t bytes = 0;
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : p(o.p), bytes(o.bytes) {
        o.p = nullptr;
        o.bytes = 0;
    }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            if (p != nullptr) (void)hipFree(p);
            p = o.p;
            bytes = o.bytes;
            o.p = nullptr;
            o.bytes = 0;
        }
        return *this;
    }
    ~DevBuf() {
        if (p != nullptr) (void)hipFree(p);
    }
    void alloc(size_t b) {
        if (bytes >= b) return;
        if (p != nullptr) (void)hipFree(p);
        bytes = b;
        HIPCK(hipMalloc(&p, b + LING3_TAIL_PAD));
    }
};

unsigned g_state = 20261130u;
unsigned Rnd() {
    g_state = g_state * 1664525u + 1013904223u;
    return g_state;
}

// ---------------------------------------------------------------------------
// the dumped grouping
// ---------------------------------------------------------------------------
struct Record {
    int layer = -1, off = 0, n = 0, max_cnt = 0, tiles = 0, k = 0, n_out = 0;
    int type = 0, down_type = 0;
    std::vector<int> e, off_, cnt, zp;   // zp has e.size() + 1 entries
    int groups() const { return static_cast<int>(e.size()); }
    int slots() const {
        long s = 0;
        for (int c : cnt) s += c;
        return static_cast<int>(s);
    }
};

bool ParseRecords(const char* path, std::vector<Record>* out) {
    FILE* f = std::fopen(path, "r");
    if (f == nullptr) {
        std::fprintf(stderr, "cannot open %s\n", path);
        return false;
    }
    char* line = nullptr;
    size_t cap = 0;
    ssize_t len;
    Record r;
    int have = 0;
    const auto parseInts = [](char* s, std::vector<int>* v) {
        v->clear();
        while (*s != '\0') {
            char* end = nullptr;
            const long x = std::strtol(s, &end, 10);
            if (end == s) break;
            v->push_back(static_cast<int>(x));
            s = end;
            if (*s == ',') ++s;
        }
    };
    while ((len = getline(&line, &cap, f)) > 0) {
        if (std::strncmp(line, "GROUPS ", 7) == 0) {
            if (have == 5) out->push_back(r);
            r = Record();
            have = 1;
            std::sscanf(line,
                        "GROUPS layer=%d off=%d n=%d n_groups=%*d max_cnt=%d "
                        "tiles=%d k=%d n=%d type=%d down_type=%d",
                        &r.layer, &r.off, &r.n, &r.max_cnt, &r.tiles, &r.k,
                        &r.n_out, &r.type, &r.down_type);
            continue;
        }
        if (have == 0) continue;
        if (std::strncmp(line, "e=", 2) == 0) { parseInts(line + 2, &r.e); ++have; }
        else if (std::strncmp(line, "off=", 4) == 0) { parseInts(line + 4, &r.off_); ++have; }
        else if (std::strncmp(line, "cnt=", 4) == 0) { parseInts(line + 4, &r.cnt); ++have; }
        else if (std::strncmp(line, "zp=", 3) == 0) { parseInts(line + 3, &r.zp); ++have; }
    }
    if (have == 5) out->push_back(r);
    std::free(line);
    std::fclose(f);
    for (const Record& q : *out) {
        if (q.groups() <= 0 || q.zp.size() != q.e.size() + 1 ||
            q.zp.back() != q.tiles || q.k <= 0 || q.n_out <= 0) {
            std::fprintf(stderr, "malformed record layer %d off %d\n", q.layer, q.off);
            return false;
        }
    }
    return !out->empty();
}

void PrintStats(const Record& r) {
    int h[5] = {0, 0, 0, 0, 0};
    int mx = 0;
    for (int c : r.cnt) {
        if (c <= 8) ++h[0];
        else if (c <= 16) ++h[1];
        else if (c <= 32) ++h[2];
        else if (c <= 64) ++h[3];
        else ++h[4];
        mx = std::max(mx, c);
    }
    const double mean = (double)r.slots() / (double)r.groups();
    std::printf("STATS layer=%d off=%d n=%d slots=%d groups=%d tiles=%d max_cnt=%d mean=%.2f "
                "hist<=8:%d 9-16:%d 17-32:%d 33-64:%d >64:%d unused_experts=%d\n",
                r.layer, r.off, r.n, r.slots(), r.groups(), r.tiles, mx, mean, h[0], h[1],
                h[2], h[3], h[4], 512 - r.groups());
}

// ---------------------------------------------------------------------------
// weights of one shape: 512 experts x n rows x k, random codes, finite scales
// ---------------------------------------------------------------------------
void FillWeights(std::vector<uint8_t>* w, int qtype, int n_expert, int n, int k) {
    const size_t rb = ling3_row_bytes(qtype, k);
    const int tsz = ling3_type_size(qtype);
    w->assign((size_t)n_expert * (size_t)n * rb, 0);
    for (size_t i = 0; i < w->size(); ++i) (*w)[i] = (uint8_t)(Rnd() >> 24);
    const int doff = (qtype == LING3_Q6_K) ? 208 : 0;
    for (size_t b = 0; b * tsz + tsz <= w->size(); ++b) {
        uint8_t* blk = w->data() + b * tsz;
        blk[doff] = 0x00;      // fp16 1.0: d for the ggml types, Q6_K's d
        blk[doff + 1] = 0x3c;
        if (qtype == LING3_Q4_1) { blk[2] = 0x00; blk[3] = 0x00; }   // m = 0
        if (qtype == LING3_Q4_0_ROCMFP4) { blk[16] = 0x38; blk[17] = 0x38; }
    }
}

// Device data of one (part, type, k, n): the weight stack, the slot rows of
// the activation, the routing weights (down only), the quantised tiles and
// y (sized for the largest record of the selection). Built once, reused.
struct Shape {
    int qtype = 0, k = 0, n = 0;
    bool down = false;
    DevBuf w, x, wsc, q8, y;
    int tiles16_max = 0, slots_max = 0;
};

// One replay's grouping: BN-token tile prefix in zp (BN 16: the dumped arrays
// verbatim), slot -> activation tile/lane, and the derived grid / byte counts.
struct Call {
    int bm = 64, bn = 16, bk = 4;
    std::vector<int> e, off, cnt, zp, dest;
    DevBuf de, doff, dcnt, dzp, ddest;
    int grid_y = 0, tiles16 = 0, slots = 0;
    unsigned long long wbytes_useful = 0;   // each used expert's matrix once
};

// The grouping for BN: at BN 16 it is the record verbatim; at BN > 16 every
// group is padded to whole BN tiles (the kernel's act_tile0 = zp[g] +
// z * kTokTiles), zp becomes the BN-tile prefix and dest follows. `off` stays
// the slot offset either way: the kernel indexes y by off + tok.
void BuildCall(const Record& r, bool down, int bn, Call* c) {
    const int G = r.groups();
    const int kt = bn / 16;
    c->bn = bn;
    c->e = r.e; c->cnt = r.cnt; c->off = r.off_;
    c->zp.assign((size_t)G + 1, 0);
    for (int g = 0; g < G; ++g) c->zp[(size_t)g + 1] = c->zp[(size_t)g] + (r.cnt[(size_t)g] + bn - 1) / bn;
    c->slots = r.slots();
    c->grid_y = c->zp[(size_t)G];
    c->tiles16 = c->grid_y * kt;
    c->dest.assign((size_t)r.n * 8, 0);
    for (int g = 0; g < G; ++g) {
        for (int cl = 0; cl < r.cnt[(size_t)g]; ++cl) {
            const int j = r.off_[(size_t)g] + cl;
            const int t16 = c->zp[(size_t)g] + (cl / bn) * kt + (cl % bn) / 16;
            c->dest[(size_t)j] = (t16 << 4) | (cl & 15);
        }
    }
    const size_t rb = ling3_row_bytes(down ? r.down_type : r.type, down ? r.n_out : r.k);
    const int nn = down ? r.k : r.n_out;
    c->wbytes_useful = (unsigned long long)G * (unsigned long long)nn * rb;
}

int TypeFromName(const char* s) {
    if (!std::strcmp(s, "record")) return 0;
    if (!std::strcmp(s, "q4_0")) return LING3_Q4_0;
    if (!std::strcmp(s, "q4_1")) return LING3_Q4_1;
    if (!std::strcmp(s, "q5_0")) return LING3_Q5_0;
    if (!std::strcmp(s, "q8_0")) return LING3_Q8_0;
    if (!std::strcmp(s, "q6_k")) return LING3_Q6_K;
    if (!std::strcmp(s, "fp4")) return LING3_Q4_0_ROCMFP4;
    if (!std::strcmp(s, "q4_0l16")) return 1002;   // bench code: Q4_0, d as one 16-bit load
    return -1;
}
const char* TypeName(int t) {
    switch (t) {
        case LING3_Q4_0: return "q4_0";
        case LING3_Q4_1: return "q4_1";
        case LING3_Q5_0: return "q5_0";
        case LING3_Q8_0: return "q8_0";
        case LING3_Q6_K: return "q6_k";
        case LING3_Q4_0_ROCMFP4: return "fp4";
        case 1002: return "q4_0l16";
        default: return "?";
    }
}

struct Timing {
    double ms_mean = 0, ms_min = 0;
};

Timing Time(const Call& c, const Shape& s, int iters, int warm) {
    std::vector<hipEvent_t> ev((size_t)iters + 1);
    for (auto& e : ev) HIPCK(hipEventCreate(&e));
    const auto launch = [&]() {
        const size_t rb = ling3_row_bytes(s.qtype == 1002 ? LING3_Q4_0 : s.qtype, s.k);
        int rc;
        if (s.qtype == LING3_Q4_0 || s.qtype == LING3_Q4_0_ROCMFP4 || s.qtype == 1002) {
            rc = ling3_wmma_gemm_grp_tile(
                c.bm, c.bn, c.bk, s.qtype, s.w.p, (size_t)s.n * rb, (const int*)c.de.p,
                (const int*)c.doff.p, (const int*)c.dcnt.p, (const int*)c.dzp.p,
                (int)c.e.size(), c.grid_y, s.q8.p, (float*)s.y.p,
                s.wsc.p != nullptr ? (const float*)s.wsc.p : nullptr, s.k, s.n);
        } else {
            // outside the sweep entry: the production launcher, whose BK is
            // LING3_MOE_V2 (set at start-up to this run's single bk)
            if (c.bm != 64 || c.bn != 16) {
                std::fprintf(stderr, "type %d runs only at the production tile <64, 16>\n", s.qtype);
                std::exit(3);
            }
            rc = ling3_wmma_gemm_grp(
                s.qtype, s.w.p, (size_t)s.n * rb, (const int*)c.de.p, (const int*)c.doff.p,
                (const int*)c.dcnt.p, (const int*)c.dzp.p, (int)c.e.size(), c.grid_y,
                s.q8.p, (float*)s.y.p,
                s.wsc.p != nullptr ? (const float*)s.wsc.p : nullptr, s.k, s.n);
        }
        if (rc != LING3_OK) {
            std::fprintf(stderr, "gemm_grp rc=%d (%dx%dx%d type %d)\n", rc, c.bm, c.bn, c.bk,
                         s.qtype);
            std::exit(3);
        }
    };
    for (int i = 0; i < warm; ++i) launch();
    HIPCK(hipDeviceSynchronize());
    HIPCK(hipEventRecord(ev[0]));
    for (int i = 0; i < iters; ++i) {
        launch();
        HIPCK(hipEventRecord(ev[(size_t)i + 1]));
    }
    HIPCK(hipEventSynchronize(ev[(size_t)iters]));
    Timing t;
    t.ms_min = 1e30;
    for (int i = 0; i < iters; ++i) {
        float ms = 0;
        HIPCK(hipEventElapsedTime(&ms, ev[(size_t)i], ev[(size_t)i + 1]));
        t.ms_mean += ms;
        t.ms_min = std::min(t.ms_min, (double)ms);
    }
    t.ms_mean /= iters;
    for (auto& e : ev) (void)hipEventDestroy(e);
    return t;
}

}  // namespace

int main(int argc, char** argv) {
    std::setbuf(stdout, nullptr);
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: %s <groups-file> <record=i|layer=i|all> "
                     "[types=q4_0,fp4|record] [parts=gate] [bk=4] [bm=64|all] "
                     "[bn=16|all] [iters=20] [warm=3] [probe=1]\n",
                     argv[0]);
        return 2;
    }
    std::vector<Record> recs;
    if (!ParseRecords(argv[1], &recs)) return 2;

    const std::string sel = argv[2];
    std::vector<int> types{LING3_Q4_0, LING3_Q4_0_ROCMFP4};
    std::vector<std::string> parts{"gate"};
    int bk = 4, iters = 20, warm = 3, probe = 0;
    std::string bm_s = "64", bn_s = "16";
    const auto split = [](const char* s, std::vector<std::string>* out) {
        out->clear();
        const char* p = s;
        while (*p != '\0') {
            const char* q = std::strchr(p, ',');
            if (q == nullptr) { out->push_back(p); break; }
            out->push_back(std::string(p, (size_t)(q - p)));
            p = q + 1;
        }
    };
    for (int i = 3; i < argc; ++i) {
        char key[32] = {0};
        char val[256] = {0};
        if (std::sscanf(argv[i], "%31[^=]=%255s", key, val) != 2) {
            std::fprintf(stderr, "bad option %s\n", argv[i]);
            return 2;
        }
        std::vector<std::string> list;
        if (!std::strcmp(key, "types")) {
            types.clear();
            split(val, &list);
            for (const auto& s : list) {
                const int t = TypeFromName(s.c_str());
                if (t < 0) { std::fprintf(stderr, "unknown type %s\n", s.c_str()); return 2; }
                types.push_back(t);
            }
        } else if (!std::strcmp(key, "parts")) {
            split(val, &parts);
            for (const auto& s : parts)
                if (s != "gate" && s != "up" && s != "down") {
                    std::fprintf(stderr, "bad part %s\n", s.c_str());
                    return 2;
                }
        } else if (!std::strcmp(key, "bk")) bk = std::atoi(val);
        else if (!std::strcmp(key, "bm")) bm_s = val;
        else if (!std::strcmp(key, "bn")) bn_s = val;
        else if (!std::strcmp(key, "iters")) iters = std::atoi(val);
        else if (!std::strcmp(key, "warm")) warm = std::atoi(val);
        else if (!std::strcmp(key, "probe")) probe = std::atoi(val);
        else { std::fprintf(stderr, "unknown option %s\n", key); return 2; }
    }
    std::vector<int> bks;
    if (bk <= 0) bks = {2, 4, 8}; else bks = {bk};
    std::vector<int> bms, bns;
    if (bm_s == "all") bms = {32, 64, 128}; else bms = {std::atoi(bm_s.c_str())};
    if (bn_s == "all") bns = {16, 32, 64}; else bns = {std::atoi(bn_s.c_str())};

    // The production launcher's BK is read once per process (MoeV2): pin it
    // to this run's single bk before anything calls it.
    if (bks.size() == 1) (void)setenv("LING3_MOE_V2", bks[0] == 4 ? "4" : bks[0] == 8 ? "1" : "0", 1);
    hipDeviceProp_t dp{};
    HIPCK(hipGetDeviceProperties(&dp, 0));
    std::printf("DEVICE %s gcnArchName=%s CUs=%d clock=%.0f MHz memclock=%.0f MHz bus=%d bit "
                "maxThreads/CU=%d sharedMem/CU=%zu KB regs/CU=%d L2=%d MB\n",
                dp.name, dp.gcnArchName, dp.multiProcessorCount, dp.clockRate / 1000.0,
                dp.memoryClockRate / 1000.0, dp.memoryBusWidth, dp.maxThreadsPerMultiProcessor,
                (size_t)dp.sharedMemPerMultiprocessor / 1024, dp.regsPerBlock,
                (int)(dp.l2CacheSize >> 20));
    std::printf("BIN %s %s\n", ling3_wmma_version(), __FILE__);

    // ---- occupancy table --------------------------------------------------
    if (probe) {
        for (int t : types)
            for (int m : bms)
                for (int nn : bns)
                    for (int kb : bks) {
                        int o[5] = {0, 0, 0, 0, 0};
                        const int rc = ling3_wmma_grp_probe(m, nn, kb, t, o);
                        if (rc == LING3_ERR_ARG) continue;
                        if (rc != LING3_OK) {
                            std::printf("PROBE type=%s %dx%dx%d rc=%d\n", TypeName(t), m, nn, kb, rc);
                            continue;
                        }
                        std::printf("PROBE type=%s %dx%dx%d blocks/CU=%d lds=%d B vgpr=%d spill=%d B "
                                    "maxThreads=%d waves64/CU=%d\n",
                                    TypeName(t), m, nn, kb, o[0], o[1], o[2], o[3], o[4],
                                    o[0] * (o[4] / 64));
                    }
        return 0;
    }

    // ---- selection --------------------------------------------------------
    std::vector<const Record*> rs;
    for (size_t i = 0; i < recs.size(); ++i) {
        const Record& r = recs[i];
        if (sel == "all" || (sel.rfind("record=", 0) == 0 && (int)i == std::atoi(sel.c_str() + 7)) ||
            (sel.rfind("layer=", 0) == 0 && r.layer == std::atoi(sel.c_str() + 6)))
            rs.push_back(&r);
    }
    if (rs.empty()) {
        std::fprintf(stderr, "no record matches %s (%zu records)\n", sel.c_str(), recs.size());
        return 2;
    }
    std::printf("SELECT %s records=%zu layers=%d..%d\n", sel.c_str(), rs.size(),
                rs.front()->layer, rs.back()->layer);
    for (const Record* r : rs) PrintStats(*r);

    // ---- device data per (part, type, shape) ------------------------------
    std::map<std::string, Shape> shapes;
    const auto shapeFor = [&](const Record& r, bool down, int qtype) -> Shape& {
        char key[96];
        const int kk = down ? r.n_out : r.k, nn = down ? r.k : r.n_out;
        std::snprintf(key, sizeof key, "%d:%d:%d:%d", down ? 1 : 0, qtype, kk, nn);
        auto it = shapes.find(key);
        if (it != shapes.end()) return it->second;
        Shape s;
        s.qtype = qtype; s.k = kk; s.n = nn; s.down = down;
        std::vector<uint8_t> wh;
        FillWeights(&wh, qtype == 1002 ? LING3_Q4_0 : qtype, 512, nn, kk);
        s.w.alloc(wh.size());
        HIPCK(hipMemcpy(s.w.p, wh.data(), wh.size(), hipMemcpyHostToDevice));
        std::vector<float> xh((size_t)r.n * 8 * (size_t)kk);
        for (float& v : xh) v = ((float)(Rnd() & 0xffff) / 65535.0f - 0.5f) * 2.0f;
        s.x.alloc(xh.size() * sizeof(float));
        HIPCK(hipMemcpy(s.x.p, xh.data(), xh.size() * sizeof(float), hipMemcpyHostToDevice));
        if (down) {
            std::vector<float> wsh((size_t)r.n * 8);
            for (float& v : wsh) v = (float)(Rnd() & 0xffff) / 65535.0f;
            s.wsc.alloc(wsh.size() * sizeof(float));
            HIPCK(hipMemcpy(s.wsc.p, wsh.data(), wsh.size() * sizeof(float), hipMemcpyHostToDevice));
        }
        for (const Record* rp : rs) {
            // the padded BN-tile layout of the sweep can hold more 16-tiles
            // than the record's own count (33 tokens: 3 tiles at BN 16, 4 at
            // BN 32), so size for every BN in play
            for (int nn : bns) {
                long t16 = 0;
                for (int c : rp->cnt) t16 += (long)((c + nn - 1) / nn) * (nn / 16);
                s.tiles16_max = std::max(s.tiles16_max, (int)t16);
            }
            s.slots_max = std::max(s.slots_max, rp->slots());
        }
        s.q8.alloc((size_t)s.tiles16_max * (size_t)(kk / 32) * LING3_WMMA_ACT_TILE_BYTES);
        s.y.alloc((size_t)s.slots_max * (size_t)nn * sizeof(float));
        return shapes.emplace(key, std::move(s)).first->second;
    };
    // per record: the quantised activation tiles (written once per record
    // per shape; the grouping of the tile sweep variants indexes into them)
    const auto stage = [&](const Record& r, bool down, int bn, Shape& s, Call* c) {
        BuildCall(r, down, bn, c);
        c->de.alloc(c->e.size() * sizeof(int));
        c->doff.alloc(c->off.size() * sizeof(int));
        c->dcnt.alloc(c->cnt.size() * sizeof(int));
        c->dzp.alloc(c->zp.size() * sizeof(int));
        c->ddest.alloc(c->dest.size() * sizeof(int));
        HIPCK(hipMemcpy(c->de.p, c->e.data(), c->e.size() * sizeof(int), hipMemcpyHostToDevice));
        HIPCK(hipMemcpy(c->doff.p, c->off.data(), c->off.size() * sizeof(int), hipMemcpyHostToDevice));
        HIPCK(hipMemcpy(c->dcnt.p, c->cnt.data(), c->cnt.size() * sizeof(int), hipMemcpyHostToDevice));
        HIPCK(hipMemcpy(c->dzp.p, c->zp.data(), c->zp.size() * sizeof(int), hipMemcpyHostToDevice));
        HIPCK(hipMemcpy(c->ddest.p, c->dest.data(), c->dest.size() * sizeof(int), hipMemcpyHostToDevice));
        // the quantiser writes only the slots' lanes: clear so the padding
        // lanes of a padded tile hold zeros, not a previous record's codes
        HIPCK(hipMemset(s.q8.p, 0, s.q8.bytes));
        const int rc = ling3_wmma_quant((const float*)s.x.p, nullptr, (const int*)c->ddest.p,
                                        s.q8.p, c->slots, s.k);
        if (rc != LING3_OK) {
            std::fprintf(stderr, "quant rc=%d\n", rc);
            return 3;
        }
        return 0;
    };

    // byte-diff stats for the identity prints below
    const auto diffstats = [](const std::vector<float>& a, const std::vector<float>& b,
                              double& mx, size_t& nd, double& mr) {
        mx = 0; nd = 0; mr = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (std::memcmp(&a[i], &b[i], sizeof(float)) == 0) continue;
            ++nd;
            const double d = std::fabs((double) a[i] - (double) b[i]);
            if (d > mx) mx = d;
            const double den = std::fabs((double) a[i]);
            const double rr = d / (den > 1e-30 ? den : 1e-30);
            if (rr > mr) mr = rr;
        }
    };

    // ---- fidelity check: the sweep launcher at production's tile IS the
    // production instantiation -- same output bytes as ling3_wmma_gemm_grp,
    // on the first record's gate GEMM. Production's grouped tile is
    // <128,16,2> for Q4_0 (GrpTile<WtQ4_0>) and <64,16,bks[0]> for the rest,
    // so only a single-bk run can be pinned. For Q4_0 also compare the old
    // <64,16,4> tile's bytes: the gate is that the row tile changes
    // the request schedule, not the per-output K order. ---------------------
    if (bks.size() != 1) {
        std::printf("FIDELITY skipped: multi-bk run (the production launcher's BK is fixed per process)\n");
    } else {
        const Record& r = *rs.front();
        Shape& s = shapeFor(r, false, r.type);
        Call c;
        if (stage(r, false, 16, s, &c) != 0) return 3;
        const size_t rb = ling3_row_bytes(r.type, s.k);
        int rc = ling3_wmma_gemm_grp(r.type, s.w.p, (size_t)s.n * rb, (const int*)c.de.p,
                                     (const int*)c.doff.p, (const int*)c.dcnt.p,
                                     (const int*)c.dzp.p, (int)c.e.size(), c.grid_y, s.q8.p,
                                     (float*)s.y.p, nullptr, s.k, s.n);
        if (rc != LING3_OK) { std::fprintf(stderr, "production launcher rc=%d\n", rc); return 3; }
        std::vector<float> y0((size_t)c.slots * (size_t)s.n);
        HIPCK(hipMemcpy(y0.data(), s.y.p, y0.size() * sizeof(float), hipMemcpyDeviceToHost));
        const bool q4 = r.type == LING3_Q4_0;
        const int pbm = q4 ? 128 : 64;
        // production BK is the run's (LING3_MOE_V2) BK for every type: Q4_0
        // differs only in its 128-row BM
        const int pbk = bks[0];
        HIPCK(hipMemset(s.y.p, 0, y0.size() * sizeof(float)));
        c.bm = pbm; c.bn = 16; c.bk = pbk;
        const Timing tm = Time(c, s, 1, 0);
        std::vector<float> y1(y0.size());
        HIPCK(hipMemcpy(y1.data(), s.y.p, y1.size() * sizeof(float), hipMemcpyDeviceToHost));
        const bool same = std::memcmp(y0.data(), y1.data(), y0.size() * sizeof(float)) == 0;
        double nz = 0;
        for (float v : y0) nz += (v != 0.0f) ? 1.0 : 0.0;
        std::printf("FIDELITY <%d,16,%d> sweep launcher vs ling3_wmma_gemm_grp (LING3_MOE_V2=%s): "
                    "%s (%zu bytes, %.0f%% non-zero, layer %d gate, one sweep call %.3f ms)\n",
                    pbm, pbk, getenv("LING3_MOE_V2") ? getenv("LING3_MOE_V2") : "?",
                    same ? "IDENTICAL" : "DIFFER", y0.size() * sizeof(float),
                    100.0 * nz / (double)y0.size(), r.layer, tm.ms_mean);
        if (!same) ++g_fail;
        // control: the production launcher run twice on the same staged data
        // must be byte-identical; otherwise the compares below are not gates
        {
            HIPCK(hipMemset(s.y.p, 0, y0.size() * sizeof(float)));
            int rc0 = ling3_wmma_gemm_grp(r.type, s.w.p, (size_t)s.n * rb,
                                          (const int*)c.de.p, (const int*)c.doff.p,
                                          (const int*)c.dcnt.p, (const int*)c.dzp.p,
                                          (int)c.e.size(), c.grid_y, s.q8.p,
                                          (float*)s.y.p, nullptr, s.k, s.n);
            if (rc0 != LING3_OK) { std::fprintf(stderr, "production rerun rc=%d\n", rc0); return 3; }
            std::vector<float> y0b(y0.size());
            HIPCK(hipMemcpy(y0b.data(), s.y.p, y0b.size() * sizeof(float), hipMemcpyDeviceToHost));
            const bool self = std::memcmp(y0.data(), y0b.data(), y0.size() * sizeof(float)) == 0;
            std::printf("SELF-IDENTITY production twice (gate, BM %d): %s\n", pbm,
                        self ? "IDENTICAL" : "DIFFER");
            if (!self) ++g_fail;
        }
        if (q4) {
            HIPCK(hipMemset(s.y.p, 0, y0.size() * sizeof(float)));
            c.bm = 64; c.bn = 16; c.bk = 4;
            const Timing tm2 = Time(c, s, 1, 0);
            std::vector<float> y2(y0.size());
            HIPCK(hipMemcpy(y2.data(), s.y.p, y2.size() * sizeof(float), hipMemcpyDeviceToHost));
            const bool same2 = std::memcmp(y0.data(), y2.data(), y0.size() * sizeof(float)) == 0;
            std::printf("TILE-IDENTITY Q4_0 production <128,16,BK(env %s)> vs old <64,16,4>: %s "
                        "(%zu bytes, layer %d gate, old tile %.3f ms)\n",
                        getenv("LING3_MOE_V2") ? getenv("LING3_MOE_V2") : "?",
                        same2 ? "IDENTICAL" : "DIFFER", y0.size() * sizeof(float),
                        r.layer, tm2.ms_mean);
            { double mx; size_t nd; double mr; diffstats(y0, y2, mx, nd, mr);
              if (nd) std::printf("TILE-IDENTITY-DIFF gate n_diff=%zu max_abs=%.3e max_rel=%.3e\n", nd, mx, mr); }

            // the same record's DOWN GEMM (k=768, n=2560): the gate replay
            // above never covers that shape
            Shape& sd = shapeFor(r, true, r.type);
            Call cd;
            if (stage(r, true, 16, sd, &cd) != 0) return 3;
            const size_t rbd = ling3_row_bytes(r.type, sd.k);
            int rcd = ling3_wmma_gemm_grp(r.type, sd.w.p, (size_t)sd.n * rbd,
                                          (const int*)cd.de.p, (const int*)cd.doff.p,
                                          (const int*)cd.dcnt.p, (const int*)cd.dzp.p,
                                          (int)cd.e.size(), cd.grid_y, sd.q8.p,
                                          (float*)sd.y.p,
                                          sd.wsc.p != nullptr ? (const float*)sd.wsc.p : nullptr,
                                          sd.k, sd.n);
            if (rcd != LING3_OK) { std::fprintf(stderr, "production down rc=%d\n", rcd); return 3; }
            std::vector<float> yd0((size_t)cd.slots * (size_t)sd.n);
            HIPCK(hipMemcpy(yd0.data(), sd.y.p, yd0.size() * sizeof(float), hipMemcpyDeviceToHost));
            {
                HIPCK(hipMemset(sd.y.p, 0, yd0.size() * sizeof(float)));
                int rcd2 = ling3_wmma_gemm_grp(r.type, sd.w.p, (size_t)sd.n * rbd,
                                               (const int*)cd.de.p, (const int*)cd.doff.p,
                                               (const int*)cd.dcnt.p, (const int*)cd.dzp.p,
                                               (int)cd.e.size(), cd.grid_y, sd.q8.p,
                                               (float*)sd.y.p,
                                               sd.wsc.p != nullptr ? (const float*)sd.wsc.p : nullptr,
                                               sd.k, sd.n);
                if (rcd2 != LING3_OK) { std::fprintf(stderr, "production down rerun rc=%d\n", rcd2); return 3; }
                std::vector<float> yd0b(yd0.size());
                HIPCK(hipMemcpy(yd0b.data(), sd.y.p, yd0b.size() * sizeof(float), hipMemcpyDeviceToHost));
                const bool selfd = std::memcmp(yd0.data(), yd0b.data(), yd0.size() * sizeof(float)) == 0;
                std::printf("SELF-IDENTITY production twice (down, BM 128): %s\n",
                            selfd ? "IDENTICAL" : "DIFFER");
                if (!selfd) ++g_fail;
            }
            HIPCK(hipMemset(sd.y.p, 0, yd0.size() * sizeof(float)));
            cd.bm = 64; cd.bn = 16; cd.bk = 4;
            const Timing tm3 = Time(cd, sd, 1, 0);
            std::vector<float> yd1(yd0.size());
            HIPCK(hipMemcpy(yd1.data(), sd.y.p, yd1.size() * sizeof(float), hipMemcpyDeviceToHost));
            const bool samed = std::memcmp(yd0.data(), yd1.data(), yd0.size() * sizeof(float)) == 0;
            std::printf("TILE-IDENTITY-DOWN Q4_0 production <128,16,BK(env %s)> vs old <64,16,4>: %s "
                        "(%zu bytes, layer %d down k=%d n=%d, old tile %.3f ms)\n",
                        getenv("LING3_MOE_V2") ? getenv("LING3_MOE_V2") : "?",
                        samed ? "IDENTICAL" : "DIFFER", yd0.size() * sizeof(float),
                        r.layer, sd.k, sd.n, tm3.ms_mean);
            { double mx; size_t nd; double mr; diffstats(yd0, yd1, mx, nd, mr);
              if (nd) std::printf("TILE-IDENTITY-DOWN-DIFF down n_diff=%zu max_abs=%.3e max_rel=%.3e\n", nd, mx, mr); }
        }
    }

    // ---- measurements -----------------------------------------------------
    // Staging is per (record, part, bn): the tile variants with the same BN
    // share it (BM and BK do not touch the grouping or the tile layout).
    for (const auto& part : parts) {
        const bool down = part == "down";
        for (int bn : bns) {
            // staged calls for every record at this BN, per type
            std::map<int, std::vector<Call>> staged;
            std::map<int, std::vector<Shape*>> staged_shape;
            std::vector<int> rec_types;
            for (int t : types) {
                std::vector<Call>& cs = staged[t];
                std::vector<Shape*>& ss = staged_shape[t];
                for (const Record* rp : rs) {
                    const Record& r = *rp;
                    const int qt = (t == 0) ? (down ? r.down_type : r.type) : t;
                    Shape& s = shapeFor(r, down, qt);
                    cs.emplace_back();
                    ss.push_back(&s);
                    if (stage(r, down, bn, s, &cs.back()) != 0) return 3;
                }
            }
            for (int bm : bms)
                for (int kb : bks)
                    for (int t : types) {
                        if (bm == 32 && bn == 16) continue;   // WM 4 needs BM % 64 == 0
                        double ms_sum = 0, flops_sum = 0, bytes_sum = 0;
                        unsigned long long useful_sum = 0;
                        size_t ran = 0;
                        for (size_t i = 0; i < rs.size(); ++i) {
                            const Record& r = *rs[i];
                            Call& c = staged[t][i];
                            Shape& s = *staged_shape[t][i];
                            c.bm = bm; c.bn = bn; c.bk = kb;
                            if (c.tiles16 > s.tiles16_max) {
                                std::fprintf(stderr, "tiles %d > staged %d\n", c.tiles16, s.tiles16_max);
                                return 3;
                            }
                            // weight bytes per call depend on BM (row tiles)
                            const size_t rb = ling3_row_bytes(s.qtype == 1002 ? LING3_Q4_0 : s.qtype, s.k);
                            const int row_tiles = (s.n + bm - 1) / bm;
                            const unsigned long long wbytes = (unsigned long long)c.grid_y *
                                (unsigned long long)row_tiles * (unsigned long long)bm * rb;
                            int o[5] = {0, 0, 0, 0, 0};
                            const int prc = ling3_wmma_grp_probe(bm, bn, kb, s.qtype, o);
                            const Timing tm = Time(c, s, iters, warm);
                            const double useful = 2.0 * (double)c.slots * (double)s.k * (double)s.n;
                            const double tf = useful / (tm.ms_mean * 1e-3) / 1e12;
                            const double gbs = (double)wbytes / (tm.ms_mean * 1e-3) / 1e9;
                            std::printf("BENCH layer=%d off=%d part=%s type=%s tile=%dx%dx%d slots=%d "
                                        "groups=%d tiles16=%d grid_y=%d k=%d n=%d ms=%.4f ms_min=%.4f "
                                        "TF/s=%.3f wMB=%.1f GB/s=%.1f usefulMB=%.1f blocks/CU=%d lds=%d "
                                        "vgpr=%d spill=%d\n",
                                        r.layer, r.off, part.c_str(), TypeName(s.qtype), bm, bn, kb,
                                        c.slots, (int)c.e.size(), c.tiles16, c.grid_y, s.k, s.n,
                                        tm.ms_mean, tm.ms_min, tf, wbytes / 1e6, gbs,
                                        c.wbytes_useful / 1e6, prc == LING3_OK ? o[0] : -1,
                                        prc == LING3_OK ? o[1] : -1, prc == LING3_OK ? o[2] : -1,
                                        prc == LING3_OK ? o[3] : -1);
                            ms_sum += tm.ms_mean;
                            flops_sum += useful;
                            bytes_sum += (double)wbytes;
                            useful_sum += c.wbytes_useful;
                            ++ran;
                        }
                        if (ran > 0)
                            std::printf("SUMMARY part=%s type=%s tile=%dx%dx%d records=%zu ms_sum=%.1f "
                                        "TF/s=%.3f GB/s=%.1f wGB=%.2f usefulGB=%.2f\n",
                                        part.c_str(), t == 0 ? "record" : TypeName(t), bm, bn, kb, ran,
                                        ms_sum, flops_sum / (ms_sum * 1e-3) / 1e12,
                                        bytes_sum / (ms_sum * 1e-3) / 1e9, bytes_sum / 1e9,
                                        (double)useful_sum / 1e9);
                    }
        }
    }
    std::printf("%s\n", g_fail == 0 ? "BENCH DONE" : "BENCH FAIL");
    return g_fail == 0 ? 0 : 1;
}
