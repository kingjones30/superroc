// The decode-step GEMV as an integer dot against a Q8_1
// activation.
//
// Why this is faster than k_gemv_wide (which stays for the non-FP4 types):
// per 32 weights the float path issued 32 separate byte loads (the ROCmFP4 block
// is 17 bytes, so no wider load is legal at the block level) plus a ue4m3 decode
// and an FMA for each one. This path issues FOUR 32-bit loads of the block's 16
// nibble bytes, expands them to int8 through the fork's perm codebook, and does
// EIGHT sdot4. That is roughly a third of the instructions for the same bytes,
// and the FP4 scale is applied once per 32 instead of once per element.
//
// Numerics: the activation is quantised to int8 with ggml's quantize_row_q8_1
// recipe (max|x| over each 32, scale = max/127, round(x/scale)), and the FP4 code
// table is exactly superroc_fp4_rocmfp4_code (the steps in use), unscaled. This is
// the fork's / ggml's computation, not superroc's float one.
//
// There is deliberately NO cache of "which vector is currently quantised". A
// pointer-keyed one would be wrong: rocm_backend.cpp reuses st->normed for every
// layer, so the second layer's rms_norm overwrites the bytes behind the pointer
// the first layer quantised, and a pointer match would then mean the wrong data.
// Every entry point here either quantises the vector it was handed or is handed
// a buffer that the caller filled for that exact call. Slots exist only so the
// expert FFN can reuse one quantisation across several matvecs it owns itself.

#include "superroc_fp4_quant.hpp"
#include "superroc_fp4_gemv_q8.hpp"
#include "superroc_fp4_q8_row.hpp"
#include "src/core/amd/wmma.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <condition_variable>
#include <map>
#include <mutex>
#include <set>
#include <vector>
#include "src/core/env.hpp"
#include "src/core/hip/rows_epilogue.hpp"
#include "src/core/rocm_fp4/fp4_steps.hpp"
namespace superroc_fp4_ks {

static int ls1_chk(const char * what) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        fprintf(stderr, "ling3 q8 %s: %s\n", what, hipGetErrorString(e));
        return SUPERROC_FP4_ERR_HIP;
    }
    return SUPERROC_FP4_OK;
}

// Opt-in, exactly "1": the SITU gate/up wave kernel writes the
// MOE_H Q8_1 slot itself (one CTA owns 32 consecutive rows = one q8_1 block), so
// the standalone superroc_fp4_quant_q8 launch after it is skipped. Read once.
static bool ls1_qfold_moe() {
    static int v = -1;
    if (v < 0) {
        const char * e = ::superroc::core::GetEnv("SUPERROC_INK_QFOLD_MOE");
        v = (e != nullptr && e[0] == '1' && e[1] == '\0') ? 1 : 0;
    }
    return v != 0;
}

// Debug check (SUPERROC_INK_QFOLD_MOE_CHECK=1). Opt-in, exactly "1": for each
// folded MoE call, compare (a) the fold kernel's hs floats with the R=1 wave
// kernel's (the R=4 geometry must not move the GEMV output bits) and (b) the
// MOE_H slot bytes the fold wrote with a standalone quant of the same hs. Read
// once.
static bool ls1_qfold_moe_check() {
    static int v = -1;
    if (v < 0) {
        const char * e = ::superroc::core::GetEnv("SUPERROC_INK_QFOLD_MOE_CHECK");
        v = (e != nullptr && e[0] == '1' && e[1] == '\0') ? 1 : 0;
    }
    return v != 0;
}

// ---------------------------------------------------------------------------
// FP4 nibble -> int8 codebook.
//
// Verbatim from the fork, ggml/rocmfp4/rocmfp4_hip_codebook.cuh
// (rocmfp4_get_int_from_codebook_16, its GGML_USE_HIP branch). Four nibbles go
// in; int2 of eight int8 comes out: .x is the LOW nibbles of bytes 0..3, which
// are elements 0..3 of the block, .y is the HIGH nibbles, elements 16..19. The
// table (fp4_steps.hpp) is exactly superroc_fp4_rocmfp4_code(nib), and tools/superroc_fp4_gemv_q8_test.cpp checks all 65536
// four-nibble words against that predicate on the device.
//
// Two things about the expression that look wrong and are not, both confirmed on
// the GPU (a perm probe and the exhaustive selftest):
//   * the perm's LOW selector is its SECOND argument and its HIGH selector is its
//     FIRST (indices 0..3 from arg2, 4..7 from arg1), which is why the fork passes
//     (values1, values0) and not the other way round;
//   * `q_odd = q4 >> 4` shifts across byte boundaries, but both uses mask with
//     0x07070707 / 0x08080808, which land entirely inside the source byte, so the
//     nibbles it reads are still the high ones. v_odd_low / v_odd_high below are
//     computed and never used -- that is the fork's code, kept so the two stay
//     line-for-line comparable.
// ---------------------------------------------------------------------------
__device__ __forceinline__ int2 ls1_fp4_codebook16(int q4) {
    const uint32_t values0 = SUPERROC_FP4_STEPS.code[0];
    const uint32_t values1 = SUPERROC_FP4_STEPS.code[1];
    const uint32_t values2 = SUPERROC_FP4_STEPS.code[2];
    const uint32_t values3 = SUPERROC_FP4_STEPS.code[3];

    const uint32_t q_even = (uint32_t) q4;
    const uint32_t q_odd  = (uint32_t) q4 >> 4;

    const uint32_t v_even_low  = __builtin_amdgcn_perm(values1, values0, q_even & 0x07070707u);
    const uint32_t v_odd_low   = __builtin_amdgcn_perm(values1, values0, q_odd  & 0x07070707u);
    const uint32_t v_even_high = __builtin_amdgcn_perm(values3, values2, q_even & 0x07070707u);
    const uint32_t v_odd_high  = __builtin_amdgcn_perm(values3, values2, q_odd  & 0x07070707u);

    const uint32_t mask_even = 0x03020100u | ((q_even & 0x08080808u) >> 1);
    const uint32_t mask_odd  = 0x03020100u | ((q_odd  & 0x08080808u) >> 1);

    return make_int2(
        __builtin_amdgcn_perm(v_even_high, v_even_low, mask_even),
        __builtin_amdgcn_perm(v_odd_high,  v_odd_low,  mask_odd));
}

// Read the 4 nibble bytes at p as a little-endian 32-bit word.
//
// The fork does this with one direct `*(const int *)p` (its
// GGML_ROCMFP4_UNALIGNED_QS_DWORD_LOAD, on for HIP), which depends on the
// hardware accepting an unaligned 32-bit global load. The first revision of this
// file did exactly that and produced a GEMV wrong against the CPU reference by
// factors of 3 to 20 on every shape, with no fault and nothing in the log to
// point at it -- the compiler will not tell you whether it honoured the
// alignment, and the address is only 4-aligned for one block in four. Four byte
// loads instead, assembled explicitly; the compiler is free to fold them back
// into whatever it likes, and the byte order no longer depends on the pointer.
__device__ __forceinline__ int ls1_ld32(const uint8_t * p) {
    return (int) ((uint32_t) p[0] | ((uint32_t) p[1] << 8) |
                  ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24));
}

// One weight block, decoded once: the two packed int8 halves and the two FP4 scales.
//
// The codebook expansion (four v_perm) is the expensive half of a block, and in the
// small-m matvec below it is done ONCE per block and reused for every activation column.
// That sharing is the whole point of the m-column form: at m = 3 the weight bytes and
// the perms are paid for once and only the eight sudot4 per column are extra.
// FOUR dwords, not one: the block's 16 nibble bytes are four independent groups of four
// elements, so each dword carries its own codes. An earlier version of this struct held a
// single vx/vy expanded from bytes 0..3 and reused it for all four dwords, which silently
// scaled every row by ~4 on three quarters of the elements -- the phase-1 GEMV gate caught
// it immediately, and that is the only reason this comment exists.
struct ls1_blk32 {
    int vx[4], vy[4];    // per dword: codes of its 4 low-nibble and 4 high-nibble elements
    float slo, shi;
};

// Reads the block's 16 nibble bytes and its 1 or 2 scale bytes -- offsets 0..17 of a 17
// or 18 byte block, and nothing else, so a row touches exactly row_bytes bytes and can
// never read past the last row of a tightly sized tensor.
__device__ __forceinline__ ls1_blk32 ls1_load_blk32(int qtype, const uint8_t * blk) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    ls1_blk32 c;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int2 v = ls1_fp4_codebook16(ls1_ld32(blk + 4 * l));
        c.vx[l] = v.x;
        c.vy[l] = v.y;
    }
    c.slo = superroc_fp4_ue4m3_half(blk[16]);
    c.shi = (qtype == SUPERROC_FP4_Q4_0_ROCMFP4) ? superroc_fp4_ue4m3_half(blk[17]) : c.slo;
    return c;
}

// The decoded block dotted with one activation block. The codebook is unscaled, so the
// only factor left is the activation's own.
__device__ __forceinline__ float ls1_dot_blk32(const ls1_blk32 & c, const int8_t * xq32,
                                               float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int * q8 = (const int *) xq32;
    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        // sudot4, not sdot4: this ROCm's clang gates sdot4 behind a target feature the
        // project's flags do not set, and the fork uses the same call (ggml_cuda_dp4a,
        // ggml/src/ggml-cuda/common.cuh:720, RDNA3/RDA4 branch). Verified on the device as
        // a bilinear form -- lane i pairs with lane i, both operands signed:
        // sudot4(true, 0x01020304, true, 0x04030201, 0, false) == 20 == 4 + 6 + 6 + 4.
        // .x against the first 16 elements of the block, .y against the last 16 --
        // which is why the second dot takes v.y and not v.x. Getting that wrong is
        // silent: it scales every row by roughly 4 and faults nothing.
        sumi0 = (int) __builtin_amdgcn_sudot4(true, c.vx[l], true, q8[l + 0], sumi0, false);
        sumi1 = (int) __builtin_amdgcn_sudot4(true, c.vy[l], true, q8[l + 4], sumi1, false);
    }
    return xd * (c.slo * (float) sumi0 + c.shi * (float) sumi1);
}

// One weight block (32 values, tsz bytes) dotted with one activation block: decode and
// dot in one call. This is the m = 1 path, and the small-m kernel below is the same maths
// with the decode hoisted out of the column loop.
__device__ __forceinline__ float ls1_dot_fp4_blk32_q8(int qtype, const uint8_t * blk,
                                                      const int8_t * xq32, float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int * q8 = (const int *) xq32;
    if (qtype == SUPERROC_FP4_Q8_0) {
        // block_q8_0: f16 d + 32 int8, value = d*q. W8A8 against the Q8_1
        // activation block: d * xd * sum(qw * xq), one scale multiply per 32.
        // ls1_ld32 reassembles the four weight bytes explicitly (same
        // alignment reason as the FP4 path above); sudot4 is the same signed
        // bilinear form the FP4 path uses. The FP4 path below is untouched.
        const float dw = superroc_fp4_fp16_to_fp32(superroc_fp4_ld16(blk));
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            sumi = (int) __builtin_amdgcn_sudot4(true, ls1_ld32(blk + 2 + 4 * l),
                                                 true, q8[l], sumi, false);
        }
        return xd * (dw * (float) sumi);
    }
    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int2 v = ls1_fp4_codebook16(ls1_ld32(blk + 4 * l));
        // sudot4, not sdot4: this ROCm's clang gates sdot4 behind a target feature the
        // project's flags do not set, and the fork uses the same call (ggml_cuda_dp4a,
        // ggml/src/ggml-cuda/common.cuh:720, RDNA3/RDA4 branch). Verified on the device as
        // a bilinear form -- lane i pairs with lane i, both operands signed:
        // sudot4(true, 0x01020304, true, 0x04030201, 0, false) == 20 == 4 + 6 + 6 + 4.
        // .x against the first 16 elements of the block, .y against the last 16 --
        // which is why the second dot takes v.y and not v.x. Getting that wrong is
        // silent: it scales every row by roughly 4 and faults nothing.
        sumi0 = (int) __builtin_amdgcn_sudot4(true, v.x, true, q8[l + 0], sumi0, false);
        sumi1 = (int) __builtin_amdgcn_sudot4(true, v.y, true, q8[l + 4], sumi1, false);
    }
    const float slo = superroc_fp4_ue4m3_half(blk[16]);
    const float shi = (qtype == SUPERROC_FP4_Q4_0_ROCMFP4) ? superroc_fp4_ue4m3_half(blk[17]) : slo;
    // The codebook is unscaled, so the only factor left is the activation's own.
    return xd * (slo * (float) sumi0 + shi * (float) sumi1);
}

// ---------------------------------------------------------------------------
// Q8_1 activation buffers, one pair per slot.
//
//   qs[0 .. k)     int8, element i at qs[i]
//   ds[0 .. k/32)  float, the scale of qs[32*b .. 32*b+32)
//
// The ROCmFP4 weight block is also 32 values, so weight block b pairs with ds[b].
// ---------------------------------------------------------------------------
enum {
    SUPERROC_FP4_LS1_SLOT_GENERIC = 0,   // superroc_fp4_gemv_fp4()'s own scratch
    SUPERROC_FP4_LS1_SLOT_FFN_X  = 1,    // the expert FFN's input, shared by gate and up
    SUPERROC_FP4_LS1_SLOT_FFN_H  = 2,    // the expert FFN's SwiGLU output, input to down
    SUPERROC_FP4_LS1_SLOT_MOE_H  = 3,    // the grouped expert FFN's SwiGLU output, input to down
    SUPERROC_FP4_LS1_SLOT_ATTN   = 4,    // st->normed, once per layer, shared by its projections
    SUPERROC_FP4_LS1_NSLOT      = 5
};

namespace {

// Hard ceiling: 64 streams x ~462 KiB (27B) is ~29 MiB of scratch, and no seat
// runs that many sessions; past it the entry refuses, it never aliases.
enum { SUPERROC_FP4_LS1_MAX_SETS = 64 };

// ---------------------------------------------------------------------------
// Slot SETS, one per decode stream. Every buffer below used to be a
// single process-global pair, so two decode streams interleaving quantize ->
// GEMV read each other's activations and `-j 1` was the only safe seat. A set
// is the same buffers with an owner: streams attach 1:1 (serve pre-attaches
// each arena stream at load; any other stream attaches lazily on first use),
// and a session's helper (drafter) stream is aliased to its owner's set
//. No free set -> the entry refuses at once with -SUPERROC_FP4_ERR_BUSY
// and the caller declines to its eager fallback; nothing in
// production waits. Growth stays per-set with the same kernels, so the `-j 1`
// path is bit-identical and unwarmed callers (tools, tests, the Flash-Next
// eager-first-pass) behave exactly as before; warmup pre-grows every set so
// no captured path allocates. alloc_count counts every slot hipMalloc and the
// test asserts it does not move across decode.
// Every load-time attach gets a set, configured or not. The load-time
// entry (superroc_fp4_slot_stream_attach_grow, from the executor constructor)
// reuses a free set and otherwise grows the table by one, up to the same
// ceiling; the caller warms the set's buffers before any step. Past the cap
// it refuses exactly like an in-launch attach. In-launch attach keeps
// refusing and is the only refusal left; configure() only pre-sizes.
// ---------------------------------------------------------------------------
struct SuperROCFp4SlotSet {
    int8_t * qs[SUPERROC_FP4_LS1_NSLOT] = {};
    float * ds[SUPERROC_FP4_LS1_NSLOT] = {};
    int cap[SUPERROC_FP4_LS1_NSLOT] = {};
    float * moe_hs = nullptr;
    int moe_hs_cap = 0;
    int * moe_rc = nullptr;
    int8_t * qs_m = nullptr;
    float * ds_m = nullptr;
    int cap_m = 0;
    float * moe_hs_m = nullptr;
    int moe_hs_m_cap = 0;
    int * moe_rc_m = nullptr;
    int8_t * qv = nullptr;
    float * dv = nullptr;
    int qv_cap = 0;
    // Super Roc QVO: the input the qv/dv pair holds, as quantised by the last
    // superroc_fp4_gemv_verify_m in this set (cleared when the pair is replaced).
    bool vq_matrix = false;  // in the order of fp4_check_matrix.inc
    const float * vq_x = nullptr;
    int vq_m = 0;
    int vq_k = 0;
};

struct SuperROCFp4SlotMgr {
    std::mutex mu;
    std::condition_variable cv;
    std::vector<SuperROCFp4SlotSet> sets = std::vector<SuperROCFp4SlotSet>(1);
    std::vector<char> busy = std::vector<char>(1, 0);
    std::map<hipStream_t, int> stream_set;
    // Helper stream -> owner (session) stream. A drafter or
    // helper stream of a session uses that session's set; the host alternates
    // the two streams (the helper's last launch is synced before the session's
    // next launch), so they never hold the set at once. One hop only: an
    // owner is never itself aliased.
    std::map<hipStream_t, hipStream_t> alias;
    // Streams already warned about a refusal, and the
    // lifetime refusal count. Production never waits; it refuses at once.
    std::set<hipStream_t> warned;
    unsigned long alloc_count = 0;
    unsigned long wait_count = 0;
    unsigned long wait_us = 0;
    unsigned long refuse_count = 0;
    bool configured = false;
};

inline SuperROCFp4SlotMgr & superroc_fp4_slots_mgr(void) {
    static SuperROCFp4SlotMgr mgr;
    return mgr;
}

// Counted malloc. Call with mgr.mu held.
static int superroc_fp4_slots_malloc(void ** p, size_t n) {
    if (hipMalloc(p, n) != hipSuccess) {
        *p = nullptr;
        return SUPERROC_FP4_ERR_HIP;
    }
    superroc_fp4_slots_mgr().alloc_count++;
    return SUPERROC_FP4_OK;
}

// Resolve stream -> set, attaching a free set when the stream is unseen. An
// aliased helper stream resolves to its owner's set. When no set is
// free the stream is REFUSED at once with -SUPERROC_FP4_ERR_BUSY: one WARN
// per stream on stderr plus a lifetime counter; production entries decline
// to their eager fallback exactly as for an unwarmed width. Host-side only
// (mutexes and map lookups), so calling it inside a captured step is legal;
// it performs no HIP call. The WARN names the declining
// launch (function + tensor width) so a fallback is diagnosable.
// grow_at_load (the load-time attach entry only) grows the table by
// one set instead of refusing, configured or not. The new set's buffers are
// empty: the load-time caller warms them before any step, never here (a
// hipMalloc inside a captured step poisons the capture). In-launch callers
// pass false and keep refusing.
static int superroc_fp4_slots_for_stream_at(hipStream_t stream, const char * func, long width,
                                        bool grow_at_load) {
    const char * const who = (func != nullptr && func[0] != '\0') ? func : "?";
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    std::unique_lock<std::mutex> lk(mgr.mu);
    const std::map<hipStream_t, int>::const_iterator it = mgr.stream_set.find(stream);
    if (it != mgr.stream_set.end()) {
        return it->second;
    }
    const std::map<hipStream_t, hipStream_t>::const_iterator al = mgr.alias.find(stream);
    if (al != mgr.alias.end()) {
        const std::map<hipStream_t, int>::const_iterator own = mgr.stream_set.find(al->second);
        if (own != mgr.stream_set.end()) {
            return own->second;
        }
        // The owner is gone (destroyed out of order): fail closed. Detach
        // drops aliases pointing at a destroyed owner, so this is reachable
        // only across a destroy race; refusing is still the safe answer.
    }
    for (size_t i = 0; i < mgr.sets.size(); ++i) {
        if (!mgr.busy[i]) {
            mgr.busy[i] = 1;
            mgr.stream_set[stream] = (int) i;
            return (int) i;
        }
    }
    if (grow_at_load && mgr.sets.size() < (size_t) SUPERROC_FP4_LS1_MAX_SETS) {
        const int grown = (int) mgr.sets.size();
        mgr.sets.resize(mgr.sets.size() + 1);
        mgr.busy.push_back(1);
        mgr.stream_set[stream] = grown;
        return grown;
    }
    mgr.refuse_count++;
    const unsigned long refusals = mgr.refuse_count;
    const bool first = mgr.warned.insert(stream).second;
    lk.unlock();
    if (first) {
        fprintf(stderr, "SUPERROC_FP4_SLOT_REFUSE stream=%p func=%s width=%ld refusals=%lu\n",
                (const void *) stream, who, width, refusals);
    }
    return -SUPERROC_FP4_ERR_BUSY;
}

// The waiting resolver. Production never calls this; it survives only
// for the unit test's exhaustion case, which proves the wait/wake machinery.
// Same resolution as above, but an unseen stream with no free set blocks on
// the condvar until a detach frees one. Waits are counted (and, with
// SUPERROC_FP4_SLOT_TRACE=1 in the environment, logged with their length).
static int superroc_fp4_slots_for_stream_wait(hipStream_t stream) {
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    std::unique_lock<std::mutex> lk(mgr.mu);
    const std::map<hipStream_t, int>::const_iterator it = mgr.stream_set.find(stream);
    if (it != mgr.stream_set.end()) {
        return it->second;
    }
    const std::map<hipStream_t, hipStream_t>::const_iterator al = mgr.alias.find(stream);
    if (al != mgr.alias.end()) {
        const std::map<hipStream_t, int>::const_iterator own = mgr.stream_set.find(al->second);
        if (own != mgr.stream_set.end()) {
            return own->second;
        }
    }
    for (size_t i = 0; i < mgr.sets.size(); ++i) {
        if (!mgr.busy[i]) {
            mgr.busy[i] = 1;
            mgr.stream_set[stream] = (int) i;
            return (int) i;
        }
    }
    static const bool trace = ::superroc::core::GetEnv("SUPERROC_FP4_SLOT_TRACE") != nullptr;
    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (;;) {
        mgr.cv.wait(lk);
        for (size_t i = 0; i < mgr.sets.size(); ++i) {
            if (!mgr.busy[i]) {
                mgr.busy[i] = 1;
                mgr.stream_set[stream] = (int) i;
                struct timespec t1;
                clock_gettime(CLOCK_MONOTONIC, &t1);
                const unsigned long us =
                    (unsigned long) (t1.tv_sec - t0.tv_sec) * 1000000ul +
                    (unsigned long) (t1.tv_nsec - t0.tv_nsec) / 1000ul;
                mgr.wait_count++;
                mgr.wait_us += us;
                if (trace) {
                    fprintf(stderr, "SUPERROC_FP4_SLOT_WAIT set=%d us=%lu\n", (int) i, us);
                }
                return (int) i;
            }
        }
    }
}

// The four growth shapes, one place each (they used to be open-coded at every
// call site). Each syncs the stream first and never frees the buffers it
// replaces (captured decode graphs keep launching with those pointers);
// growth never runs inside a capture because warmup pre-grows every set.
static int superroc_fp4_slots_grow_q8(int set, int slot, int k, hipStream_t stream,
                                  int8_t ** qs, float ** ds) {
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    std::lock_guard<std::mutex> lk(mgr.mu);
    SuperROCFp4SlotSet & S = mgr.sets[(size_t) set];
    if (k > S.cap[slot] || S.qs[slot] == nullptr || S.ds[slot] == nullptr) {
        if (hipStreamSynchronize(stream) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
        // The prior pair stays alive, not freed: decode graphs capture those pointers. The new
        // pair replaces it only once both allocations succeeded, so a failed growth leaves the
        // slot as it was.
        // +SUPERROC_FP4_TAIL_PAD so a widened tail load still has readable bytes behind
        // the last element, the same contract every other activation has here.
        int8_t * qs_new = nullptr;
        float * ds_new = nullptr;
        if (superroc_fp4_slots_malloc((void **) &qs_new, (size_t) k + SUPERROC_FP4_TAIL_PAD) != SUPERROC_FP4_OK) {
            return SUPERROC_FP4_ERR_HIP;
        }
        if (superroc_fp4_slots_malloc((void **) &ds_new,
                                  (size_t) (k / 32) * sizeof(float) + SUPERROC_FP4_TAIL_PAD) != SUPERROC_FP4_OK) {
            (void) hipFree(qs_new);
            return SUPERROC_FP4_ERR_HIP;
        }
        S.qs[slot] = qs_new;
        S.ds[slot] = ds_new;
        S.cap[slot] = k;
    }
    *qs = S.qs[slot];
    *ds = S.ds[slot];
    return SUPERROC_FP4_OK;
}

static int superroc_fp4_slots_get_q8(int set, int slot, int k,
                                 int8_t ** qs, float ** ds) {
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    std::lock_guard<std::mutex> lk(mgr.mu);
    SuperROCFp4SlotSet & S = mgr.sets[(size_t) set];
    if (S.qs[slot] == nullptr || S.cap[slot] < k) return SUPERROC_FP4_ERR_ARG;
    *qs = S.qs[slot];
    *ds = S.ds[slot];
    return SUPERROC_FP4_OK;
}

static int superroc_fp4_slots_grow_hs(int set, size_t nn, hipStream_t stream,
                                  float ** hs, int ** rc) {
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    std::lock_guard<std::mutex> lk(mgr.mu);
    SuperROCFp4SlotSet & S = mgr.sets[(size_t) set];
    if ((int) nn > S.moe_hs_cap || S.moe_hs == nullptr || S.moe_rc == nullptr) {
        if (hipStreamSynchronize(stream) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
        // The prior pair stays alive, not freed: decode graphs capture those pointers. The new
        // pair replaces it only once it is allocated and its counter is zeroed.
        float * hs_new = nullptr;
        int * rc_new = nullptr;
        if (superroc_fp4_slots_malloc((void **) &hs_new, nn * sizeof(float) + SUPERROC_FP4_TAIL_PAD) != SUPERROC_FP4_OK) {
            return SUPERROC_FP4_ERR_HIP;
        }
        if (superroc_fp4_slots_malloc((void **) &rc_new, sizeof(int)) != SUPERROC_FP4_OK) {
            (void) hipFree(hs_new);
            return SUPERROC_FP4_ERR_HIP;
        }
        if (hipMemset(rc_new, 0, sizeof(int)) != hipSuccess) {
            (void) hipFree(hs_new);
            (void) hipFree(rc_new);
            return SUPERROC_FP4_ERR_HIP;
        }
        S.moe_hs = hs_new;
        S.moe_rc = rc_new;
        S.moe_hs_cap = (int) nn;
    }
    *hs = S.moe_hs;
    *rc = S.moe_rc;
    return SUPERROC_FP4_OK;
}

static int superroc_fp4_slots_grow_q8m(int set, int total, hipStream_t stream,
                                   int8_t ** qs, float ** ds) {
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    std::lock_guard<std::mutex> lk(mgr.mu);
    SuperROCFp4SlotSet & S = mgr.sets[(size_t) set];
    if (total > S.cap_m || S.qs_m == nullptr || S.ds_m == nullptr) {
        if (hipStreamSynchronize(stream) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
        // Keep prior qs/ds alive: decode graphs capture those pointers (same reason as hs/rc below).
        // One abandoned pair per size increase per set; sizes are model constants, so this is bounded.
        int8_t * qs_new = nullptr;
        float * ds_new = nullptr;
        if (superroc_fp4_slots_malloc((void **) &qs_new, (size_t) total + SUPERROC_FP4_TAIL_PAD) != SUPERROC_FP4_OK) {
            return SUPERROC_FP4_ERR_HIP;
        }
        if (superroc_fp4_slots_malloc((void **) &ds_new,
                                  (size_t) (total / 32) * sizeof(float) + SUPERROC_FP4_TAIL_PAD) != SUPERROC_FP4_OK) {
            (void) hipFree(qs_new);
            return SUPERROC_FP4_ERR_HIP;
        }
        S.qs_m = qs_new;
        S.ds_m = ds_new;
        S.cap_m = total;
    }
    *qs = S.qs_m;
    *ds = S.ds_m;
    return SUPERROC_FP4_OK;
}

static int superroc_fp4_slots_grow_hsm(int set, size_t nn, hipStream_t stream,
                                   float ** hs, int ** rc) {
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    std::lock_guard<std::mutex> lk(mgr.mu);
    SuperROCFp4SlotSet & S = mgr.sets[(size_t) set];
    if ((int) nn > S.moe_hs_m_cap || S.moe_hs_m == nullptr || S.moe_rc_m == nullptr) {
        if (hipStreamSynchronize(stream) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
        // Keep prior hs/rc alive: decode graphs capture those pointers. Freeing
        // them lets the next malloc reuse the bytes as moe_rc_m, and a replayed
        // hs store then fails m_check with a float bit pattern.
        float * hs_new = nullptr;
        int * rc_new = nullptr;
        if (superroc_fp4_slots_malloc((void **) &hs_new, nn * sizeof(float) + SUPERROC_FP4_TAIL_PAD) != SUPERROC_FP4_OK) {
            return SUPERROC_FP4_ERR_HIP;
        }
        if (superroc_fp4_slots_malloc((void **) &rc_new, sizeof(int)) != SUPERROC_FP4_OK) {
            (void) hipFree(hs_new);
            return SUPERROC_FP4_ERR_HIP;
        }
        if (hipMemset(rc_new, 0, sizeof(int)) != hipSuccess) {
            (void) hipFree(hs_new);
            (void) hipFree(rc_new);
            return SUPERROC_FP4_ERR_HIP;
        }
        S.moe_hs_m = hs_new;
        S.moe_rc_m = rc_new;
        S.moe_hs_m_cap = (int) nn;
    }
    *hs = S.moe_hs_m;
    *rc = S.moe_rc_m;
    return SUPERROC_FP4_OK;
}

// ggml's quantize_row_q8_1, one THREAD per 32 values.
//
// Deliberately the plainest possible transcription of the reference recipe:
// serial loop, no warp shuffle, no cross-lane anything. A revision that reduced
// the maximum with __shfl_down produced the right ds but codes that disagreed
// with the CPU reference on roughly a quarter of the elements, so the bug lived
// somewhere in the shuffle that a straight transcription cannot have. This
// kernel runs at most 9 times per decoded token over at most 10 KB, so the
// coalescing it gives up is worth far less than being wrong.
//
// The signed maximum (not the magnitude) sets the scale, exactly as ggml does,
// so a block that is entirely negative gets a negative scale and its codes come
// out positive. Which of two equal-magnitude elements wins the tie does not
// matter: the two choices give scales that differ by a sign and codes that
// differ by that same sign, so the product ds * qs is the same.
__global__ void superroc_fp4_k_q8_1_quant(const float * x, int8_t * qs, float * ds, int nb) {
    const int b = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= nb) {
        return;
    }
    const float * xb = x + (size_t) b * 32;
    float amax = 0.f;
    float max = 0.f;
    for (int j = 0; j < 32; ++j) {
        const float v = xb[j];
        const float a = fabsf(v);
        if (a > amax) {
            amax = a;
            max = v;
        }
    }
    const float d = max / 127.f;
    const float id = d != 0.f ? 1.0f / d : 0.f;
    ds[b] = d;
    int8_t * qb = qs + (size_t) b * 32;
    for (int j = 0; j < 32; ++j) {
        qb[j] = (int8_t) roundf(xb[j] * id);
    }
}

// Strided-input Q8_1 quant. x holds m rows of
// k floats at stride x_stride (row r at x + r * x_stride); qv/dv are the
// contiguous [m][k] / [m][k/32] the rows GEMV consumes. Same per-block
// arithmetic as superroc_fp4_k_q8_1_quant, no staging launch.
__global__ void superroc_fp4_k_q8_1_quant_strided(const float* x,
                                                 int x_stride, int8_t* qv,
                                                 float* dv, int m, int k) {
  const int nb = m * (k / 32);
  const int b = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (b >= nb) {
    return;
  }
  const int blocks_per_row = k / 32;
  const int r = b / blocks_per_row;
  const int br = b - r * blocks_per_row;
  const float* xb = x + (size_t)r * (size_t)x_stride + (size_t)br * 32;
  float amax = 0.f;
  float max = 0.f;
  for (int j = 0; j < 32; ++j) {
    const float v = xb[j];
    const float a = fabsf(v);
    if (a > amax) {
      amax = a;
      max = v;
    }
  }
  const float d = max / 127.f;
  const float id = d != 0.f ? 1.0f / d : 0.f;
  dv[b] = d;
  int8_t* qb = qv + (size_t)b * 32;
  for (int j = 0; j < 32; ++j) {
    qb[j] = (int8_t)roundf(xb[j] * id);
  }
}

}  // namespace

// Quantise x[0..k) into slot `slot` of the calling stream's set. Returns 0 on success.
extern "C" int superroc_fp4_quant_q8(const float * x, int k, int slot, hipStream_t stream) {
    if (x == nullptr || k <= 0 || (k % 32) != 0 || slot < 0 || slot >= SUPERROC_FP4_LS1_NSLOT) {
        return SUPERROC_FP4_ERR_ARG;
    }
    const int set = superroc_fp4_slots_for_stream_at(stream, __func__, (long) k, false);
    if (set < 0) return set;  // Refused: the caller declines, never waits.
    int8_t * qs = nullptr;
    float * ds = nullptr;
    const int rc = superroc_fp4_slots_grow_q8(set, slot, k, stream, &qs, &ds);
    if (rc != SUPERROC_FP4_OK) return rc;
    const int nb = k / 32;
    const int threads = 256;
    const int blocks = (nb + threads - 1) / threads;
    superroc_fp4_k_q8_1_quant<<<blocks, threads, 0, stream>>>(x, qs, ds, nb);
    return ls1_chk("q8 quant");
}

// Reserve the FFN_X slot and return its device pointers. Does not quantise.
// The producer of the expert input writes the same Q8_1 layout as
// superroc_fp4_k_q8_1_quant, then the situ_xq entry skips the quant launch.
extern "C" int superroc_fp4_ffn_x_map(int k, hipStream_t stream, int8_t ** qs, float ** ds) {
    if (qs == nullptr || ds == nullptr || k <= 0 || (k % 32) != 0) {
        return SUPERROC_FP4_ERR_ARG;
    }
    const int set = superroc_fp4_slots_for_stream_at(stream, __func__, (long) k, false);
    if (set < 0) return set;
    return superroc_fp4_slots_grow_q8(set, SUPERROC_FP4_LS1_SLOT_FFN_X, k, stream, qs, ds);
}

extern "C" int superroc_fp4_slot_map(int slot, int k, hipStream_t stream, int8_t ** qs, float ** ds) {
    if (qs == nullptr || ds == nullptr || k <= 0 || (k % 32) != 0 ||
        slot < 0 || slot >= SUPERROC_FP4_LS1_NSLOT) {
        return SUPERROC_FP4_ERR_ARG;
    }
    const int set = superroc_fp4_slots_for_stream_at(stream, __func__, (long) k, false);
    if (set < 0) return set;
    return superroc_fp4_slots_grow_q8(set, slot, k, stream, qs, ds);
}

// One row of the integer matvec, before the cross-lane reduction: thread `threadIdx.x` and
// its stride partners walk the row's 32-value blocks. Kept separate from the kernel so the
// grouped expert FFN can use the same dot with a different thread mapping -- and, in phase 3,
// so that mapping's reduction goes through the same ls1_block_sum rather than a 32-lane one.
__device__ __forceinline__ float ls1_dot_row_q8(int qtype, const uint8_t * w,
                                                const int8_t * xq, const float * xd,
                                                int k) {
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k / 32;
    float s = 0.f;
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        s += ls1_dot_fp4_blk32_q8(qtype, w + (size_t) qb * (size_t) tsz,
                                  xq + (size_t) qb * 32, xd[qb]);
    }
    return s;
}

// ls1_dot_row_q8 for a row whose 32-value blocks are `stride` bytes apart.
__device__ __forceinline__ float ls1_dot_row_q8_stride(int qtype, const uint8_t * w,
                                                       const int8_t * xq, const float * xd,
                                                       int k, int stride) {
    const int nblk = k / 32;
    float s = 0.f;
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        s += ls1_dot_fp4_blk32_q8(qtype, w + (size_t) qb * (size_t) stride,
                                  xq + (size_t) qb * 32, xd[qb]);
    }
    return s;
}

// Byte offset of row j of expert id when K blocks interleave inside groups of `group` rows (a power
// of two): inside a group a row's blocks are group * tsz bytes apart, and group = 1 is row-major.
__device__ __forceinline__ size_t ls1_grouped_row(int id, int n_rows, int j, size_t rb, int tsz,
                                                  int group) {
    return ((size_t) id * (size_t) n_rows + (size_t) (j & -group)) * rb +
           (size_t) (j & (group - 1)) * (size_t) tsz;
}

// ---------------------------------------------------------------------------
// The matvec itself.
//
// One 64-thread CTA per output row: 64x the parallelism of a thread per row, the
// same shape k_gemv_wide uses, so the only thing that changes is what happens
// inside the loop. Threads stride over the row's 32-value blocks, so the 64
// lanes of one step cover 64 consecutive blocks = 1088 contiguous bytes; each
// lane's four 32-bit loads land in those same lines, so nothing is fetched
// twice and nothing is fetched that is not used.
//
// The reduction is warp shuffles plus one LDS slot per warp, not the five
// __syncthreads of the LDS tree: with nblk small relative to the CTA the tree
// was costing more than the loop it was reducing.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float ls1_warp_sum(float s) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down(s, off);
    }
    return s;
}

// Sum over the whole CTA, in EVERY thread.
//
// ls1_warp_sum on its own is only a 32-lane reduction: __shfl_down with offsets 16..1
// brings lanes 0..31 together and thread 0 never sees lanes 32..63. That is fine inside
// k_gemv_wide_q8, which follows it with the LDS slots and a __syncthreads, and it is
// exactly what the two grouped MoE kernels were missing in phase 2 -- they are launched
// with 64-thread CTAs, so every row silently dropped half its work. At k = 2560 that is
// 80 blocks spread over all 64 lanes and the result was wrong by 3-6x with no fault;
// at k = 512 it is 16 blocks, all on lanes 0-15, and the bug is invisible. Hence this
// helper, and hence the test running n_used = 1 AND n_used = 8 at the SAME real shape.
//
// `red` needs blockDim.x/32 floats and is reusable across calls: the trailing
// __syncthreads() is what frees it. Both barriers are reached by every thread, so the
// caller must not return early around a call.
__device__ __forceinline__ float ls1_block_sum(float s, float * red) {
    const int nw = (int) blockDim.x >> 5;
    s = ls1_warp_sum(s);
    if ((int) (threadIdx.x & 31) == 0) {
        red[threadIdx.x >> 5] = s;
    }
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; ++i) {
        t += red[i];
    }
    __syncthreads();
    return t;
}

// The 32-lane tree of ls1_warp_sum with row permutes in place of the LDS shuffles: the same
// additions in the same order, and only lane 0 of the result means anything. Every lane must be
// active.
__device__ __forceinline__ float ls1_lane0_sum(float s) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    union Bits {
        float f;
        unsigned u;
    };
    Bits a;
    Bits b;
    a.f = s;
    b.u = __builtin_amdgcn_permlanex16(0u, a.u, 0x76543210u, 0xfedcba98u, false, false);
    a.f = a.f + b.f;
    b.u = __builtin_amdgcn_permlane16(0u, a.u, 0xfedcba98u, 0x76543210u, false, false);
    a.f = a.f + b.f;
    b.u = __builtin_amdgcn_permlane16(0u, a.u, 0xba987654u, 0x3210fedcu, false, false);
    a.f = a.f + b.f;
    b.u = __builtin_amdgcn_permlane16(0u, a.u, 0x98765432u, 0x10fedcbau, false, false);
    a.f = a.f + b.f;
    b.u = __builtin_amdgcn_permlane16(0u, a.u, 0x87654321u, 0x0fedcba9u, false, false);
    a.f = a.f + b.f;
    return a.f;
}

// A row's two trees summed the way ls1_block_sum sums its two waves. With 32 blocks or fewer no
// thread past 31 has work, so the second tree is a sum of +0: adding it changes nothing, since
// 0 + x is never -0.
__device__ __forceinline__ float ls1_row_sum(float even, float odd, int nblk) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    float r = 0.f + ls1_lane0_sum(even);
    if (nblk > 32) {
        r = r + ls1_lane0_sum(odd);
    }
    return r;
}

// Launch n rows against m columns in Q8_1, one wave per group. Defined after its kernel.
static int ls1_launch_rows_q8(int qtype, const uint8_t * W, size_t rb, const int8_t * xq,
                              const float * xd, float * y, int k, int n, int m,
                              hipStream_t stream);

// The phase-1 kernel, kept because it is what the unit test compares the warp-per-row
// one against: superroc_fp4_k_gemv_wide_q8_rows must be BIT-IDENTICAL to this.
__global__ void superroc_fp4_k_gemv_wide_q8_cta64(int qtype, const uint8_t * W, size_t row_bytes,
                               const int8_t * xq, const float * xd,
                               float * y, int k, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int row = (int) blockIdx.x;
    if (row >= n) {
        return;
    }
    const uint8_t * w = W + (size_t) row * row_bytes;
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k / 32;
    __shared__ float red[32];

    float s = 0.f;
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        s += ls1_dot_fp4_blk32_q8(qtype, w + (size_t) qb * (size_t) tsz,
                                  xq + (size_t) qb * 32, xd[qb]);
    }
    s = ls1_block_sum(s, red);
    if (threadIdx.x == 0) {
        y[row] = s;
    }
}

// One launch, up to 4 matrices. Block b belongs to the matrix whose block
// range contains b; that block's local index is the row index cta64 would
// have used (or the grid-stride index the gs kernel would have used). The
// dot, the 64-thread block sum, and the lane-0 store are the cta64 body.
struct Ls1ListDev {
    const uint8_t * W;
    float * y;
    const int8_t * xq;
    const float * xd;
    unsigned long long row_bytes;
    int n;
    int blocks;
    int qtype;
    int tsz;
};

__global__ void superroc_fp4_k_gemv_q8_list(Ls1ListDev i0, Ls1ListDev i1, Ls1ListDev i2,
                                            Ls1ListDev i3, Ls1ListDev i4,
                                            Ls1ListDev i5, int count, int k) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    int local = (int) blockIdx.x;
    Ls1ListDev it = i0;
    if (count > 1 && local >= i0.blocks) {
        local -= i0.blocks;
        it = i1;
        if (count > 2 && local >= i1.blocks) {
            local -= i1.blocks;
            it = i2;
            if (count > 3 && local >= i2.blocks) {
                local -= i2.blocks;
                it = i3;
                if (count > 4 && local >= i3.blocks) {
                    local -= i3.blocks;
                    it = i4;
                    if (count > 5 && local >= i4.blocks) {
                        local -= i4.blocks;
                        it = i5;
                    }
                }
            }
        }
    }
    if (it.blocks <= 0 || local < 0 || local >= it.blocks) {
        return;
    }
    const int nblk = k / 32;
    __shared__ float red[32];
    // blocks == n is one row per CTA (cta64). blocks < n strides the way
    // superroc_fp4_k_gemv_wide_q8_gs does, with this matrix's own grid size.
    for (int row = local; row < it.n; row += it.blocks) {
        const uint8_t * w = it.W + (size_t) row * (size_t) it.row_bytes;
        float s = 0.f;
        for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
            s += ls1_dot_fp4_blk32_q8(it.qtype, w + (size_t) qb * (size_t) it.tsz,
                                      it.xq + (size_t) qb * 32, it.xd[qb]);
        }
        s = ls1_block_sum(s, red);
        if (threadIdx.x == 0) {
            it.y[row] = s;
        }
    }
}

// ---------------------------------------------------------------------------
// One WARP per row, several consecutive rows per CTA.
//
// The measured shape of the two weak decode GEMVs (from an earlier profile)
// is a lane-utilisation problem, not a bandwidth one:
//
//   superroc_fp4_k_moe_down_weighted   n_ff = 768  -> 24 blocks of 32 values, spread over a 64-lane
//                                     CTA: 24 of 64 lanes load anything, 37.5 %.
//   k_gemv_wide_q8        k    = 2560 -> 80 blocks over 64 lanes: 80 of 128 lane-slots,
//                                     62.5 %, the tail wasted on a second iteration.
//
// One warp per row fixes both: 24/32 = 75 % and 80/96 = 83 % lane occupancy. It
// also drops the CTA-wide reduction entirely -- a warp reduction is a shuffle tree
// with no LDS and no __syncthreads -- and because a CTA's warps take CONSECUTIVE
// rows, its reads span 8 x 1360 = 10,880 contiguous bytes instead of 8 separate
// 1360-byte strided ones, which is what keeps the 64-byte lines fully used even
// though a 1360-byte row is not a multiple of 64 and so straddles lines.
//
// The row loop is a grid-stride, so the grid can be sized to the machine rather
// than to n. No CTA-wide barrier exists here, which is also why `row >= n` may
// return per warp without any risk of a hang -- the old CTA-per-row kernels had
// to keep that check uniform for the sake of their __syncthreads.
__global__ void superroc_fp4_k_gemv_wide_q8_rows(int qtype, const uint8_t * W, size_t row_bytes,
                                    const int8_t * xq, const float * xd,
                                    float * y, int k, int n, int grid_rows) {
    const int lane = threadIdx.x & 31;
    const int sub = (int) (threadIdx.x >> 5);
    const int nwarps = (int) blockDim.x >> 5;
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k / 32;
    const int stride = grid_rows * nwarps;
    for (int row = blockIdx.x * nwarps + sub; row < n; row += stride) {
        const uint8_t * w = W + (size_t) row * row_bytes;
        float s = 0.f;
        for (int qb = lane; qb < nblk; qb += 32) {
            s += ls1_dot_fp4_blk32_q8(qtype, w + (size_t) qb * (size_t) tsz,
                                      xq + (size_t) qb * 32, xd[qb]);
        }
        s = ls1_warp_sum(s);
        if (lane == 0) {
            y[row] = s;
        }
    }
}

// The same shape for the down projection: one warp per output row, the n_used
// slots looped in slot order with a warp reduction and no CTA barrier.
__global__ void superroc_fp4_k_moe_down_weighted_rows(int qtype, const uint8_t * down, size_t rb_ff,
                                         const int * ids, const float * weights,
                                         const int8_t * hq, const float * hd,
                                         float * y, int n_used, int n_expert,
                                         int k, int n_ff, int grid_rows, int * rc) {
    const int lane = threadIdx.x & 31;
    const int sub = (int) (threadIdx.x >> 5);
    const int nwarps = (int) blockDim.x >> 5;
    const int nb = n_ff / 32;
    const int stride = grid_rows * nwarps;
    for (int j = blockIdx.x * nwarps + sub; j < k; j += stride) {
        float acc = 0.f;
        for (int s = 0; s < n_used; ++s) {
            const int id = ids[s];
            const bool ok = (id >= 0 && id < n_expert);
            if (!ok && lane == 0) {
                *rc = SUPERROC_FP4_ERR_ARG;
            }
            const size_t base = ok ? (((size_t) id * (size_t) k + (size_t) j) * rb_ff) : 0;
            const uint8_t * drow = down + base;
            float part = 0.f;
            for (int qb = lane; qb < nb; qb += 32) {
                part += ls1_dot_fp4_blk32_q8(qtype, drow + (size_t) qb * (size_t) superroc_fp4_type_size(qtype),
                                            hq + (size_t) s * (size_t) n_ff + (size_t) qb * 32,
                                            hd[(size_t) s * (size_t) nb + (size_t) qb]);
            }
            part = ls1_warp_sum(part);
            if (lane == 0) {
                acc += weights[s] * part;
            }
        }
        if (lane == 0) {
            y[j] = acc;
        }
    }
}

// Half-warp row pairs for nb == 16 (n_ff == 512): lanes 0-15 dot row j,
// lanes 16-31 dot row j+1, one 32-value block per lane. The warp-per-row
// kernel above leaves lanes 16-31 idle at this shape (16 blocks over 32
// lanes), halving the bytes per load instruction. Numerics: in the old
// layout lanes 16-31 hold 0, so ls1_warp_sum's offset-16 step adds 0 and
// its remaining 8/4/2/1 tree over lanes 0-15 is exactly the half-warp tree
// here (lane 16 gets the same tree over its half) -- bit-identical results
// (modulo signed zero), same slot order, weighted sums on lanes 0 and 16.
// The launcher guarantees n_ff == 512 and even k.
__global__ void fp4_k_moe_down_weighted_pairs16(int qtype, const uint8_t * down, size_t rb_ff,
                                         const int * ids, const float * weights,
                                         const int8_t * hq, const float * hd,
                                         float * y, int n_used, int n_expert,
                                         int k, int n_ff, int grid_rows, int * rc) {
    const int lane = threadIdx.x & 31;
    const int sub = (int) (threadIdx.x >> 5);
    const int nwarps = (int) blockDim.x >> 5;
    const int nb = 16;  // n_ff / 32 == 16, guaranteed by the launcher
    const int qb = lane & 15;
    const int half = lane >> 4;
    const int stride = grid_rows * nwarps;
    const int tsz = superroc_fp4_type_size(qtype);
    for (int pair = blockIdx.x * nwarps + sub; pair * 2 < k; pair += stride) {
        const int j = pair * 2 + half;
        float acc = 0.f;
        for (int s = 0; s < n_used; ++s) {
            const int id = ids[s];
            const bool ok = (id >= 0 && id < n_expert);
            if (!ok && lane == 0) {
                *rc = SUPERROC_FP4_ERR_ARG;
            }
            const size_t base = ok ? (((size_t) id * (size_t) k + (size_t) j) * rb_ff) : 0;
            const uint8_t * drow = down + base;
            float part = ls1_dot_fp4_blk32_q8(qtype, drow + (size_t) qb * (size_t) tsz,
                                            hq + (size_t) s * (size_t) n_ff + (size_t) qb * 32,
                                            hd[(size_t) s * (size_t) nb + (size_t) qb]);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                part += __shfl_down(part, off);
            }
            if (qb == 0) {
                acc += weights[s] * part;
            }
        }
        if (qb == 0) {
            y[j] = acc;
        }
    }
}

// fp4_k_moe_down_weighted_pairs16 plus one Q8_0 matvec (the side) in the same
// grid. Blocks [0, down_blocks) run the pairs16 body verbatim; the rest run
// the Q8_0 branch of Q8KBlockGEMVKernel_2Rows verbatim, one row pair per wave
// (pair = side block * nwarps + wave). The two jobs read and write disjoint
// buffers, so every output is bit-identical to the two separate launches.
struct ls1_q8_0_blk {
    __half d;
    int8_t qs[32];
};
static_assert(sizeof(ls1_q8_0_blk) == 34, "block_q8_0 must be 34 bytes");

__global__ void fp4_k_moe_down_weighted_pairs16_side(
        int qtype, const uint8_t * down, size_t rb_ff, const int * ids,
        const float * weights, const int8_t * hq, const float * hd, float * y,
        int n_used, int n_expert, int k, int n_ff, int grid_rows, int * rc,
        int down_blocks, const void * __restrict__ side_a,
        const float * __restrict__ side_x, float * __restrict__ side_y,
        size_t side_m, size_t side_k) {
    if ((int) blockIdx.x >= down_blocks) {
        const size_t tid = threadIdx.x;
        const size_t lane_id = tid & 31u;
        const size_t warp_id = tid >> 5u;
        const size_t side_blk = blockIdx.x - (unsigned) down_blocks;
        const size_t pair_idx = (side_blk * (blockDim.x >> 5u)) + warp_id;
        const size_t m0 = pair_idx * 2;
        const size_t m1 = m0 + 1;
        const size_t M = side_m;
        if (m0 >= M) {
            return;
        }
        const size_t num_blocks = side_k / 32;
        const auto * rows = static_cast<const ls1_q8_0_blk *>(side_a);
        const auto * row0_blocks = rows + (m0 * num_blocks);
        const auto * row1_blocks =
            (m1 < M) ? (rows + (m1 * num_blocks)) : nullptr;
        float sum0 = 0.0F;
        float sum1 = 0.0F;

        for (size_t b = lane_id; b < num_blocks; b += 32) {
            const float * xb = side_x + (b * 32);
            const ls1_q8_0_blk & wblk0 = row0_blocks[b];
            const float d0 = __half2float(wblk0.d);
            float blk_dot0 = 0.0F;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                blk_dot0 += static_cast<float>(wblk0.qs[i]) * xb[i];
            }
            sum0 += d0 * blk_dot0;

            if (row1_blocks != nullptr) {
                const ls1_q8_0_blk & wblk1 = row1_blocks[b];
                const float d1 = __half2float(wblk1.d);
                float blk_dot1 = 0.0F;
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    blk_dot1 += static_cast<float>(wblk1.qs[i]) * xb[i];
                }
                sum1 += d1 * blk_dot1;
            }
        }

        for (int off = 16; off > 0; off >>= 1) {
            sum0 += __shfl_xor(sum0, off);
            sum1 += __shfl_xor(sum1, off);
        }

        if (lane_id == 0) {
            side_y[m0] = sum0;
            if (m1 < M) {
                side_y[m1] = sum1;
            }
        }
        return;
    }
    const int lane = threadIdx.x & 31;
    const int sub = (int) (threadIdx.x >> 5);
    const int nwarps = (int) blockDim.x >> 5;
    const int nb = 16;  // n_ff / 32 == 16, guaranteed by the launcher
    const int qb = lane & 15;
    const int half = lane >> 4;
    const int stride = grid_rows * nwarps;
    const int tsz = superroc_fp4_type_size(qtype);
    for (int pair = blockIdx.x * nwarps + sub; pair * 2 < k; pair += stride) {
        const int j = pair * 2 + half;
        float acc = 0.f;
        for (int s = 0; s < n_used; ++s) {
            const int id = ids[s];
            const bool ok = (id >= 0 && id < n_expert);
            if (!ok && lane == 0) {
                *rc = SUPERROC_FP4_ERR_ARG;
            }
            const size_t base =
                ok ? (((size_t) id * (size_t) k + (size_t) j) * rb_ff) : 0;
            const uint8_t * drow = down + base;
            float part = ls1_dot_fp4_blk32_q8(
                qtype, drow + (size_t) qb * (size_t) tsz,
                hq + (size_t) s * (size_t) n_ff + (size_t) qb * 32,
                hd[(size_t) s * (size_t) nb + (size_t) qb]);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                part += __shfl_down(part, off);
            }
            if (qb == 0) {
                acc += weights[s] * part;
            }
        }
        if (qb == 0) {
            y[j] = acc;
        }
    }
}

// Rows-per-wave down variant. One wave owns R consecutive k rows; at each
// (slot, qb) step it issues all R rows' block dots before moving on, so the R
// rows' loads overlap. Each row keeps EXACTLY today's lane->block assignment
// (qb = lane, lane+32, ...), the same ascending-qb accumulation, the same
// ls1_warp_sum, and the same slot-order weighted add, so every output float
// is bit-identical to superroc_fp4_k_moe_down_weighted_rows. Types 100/101
// only (the situ decode dispatch below selects it); Q8 never reaches it.
template <int R>
__global__ void superroc_fp4_k_moe_down_weighted_rows_r(int qtype, const uint8_t * down, size_t rb_ff,
                                         const int * ids, const float * weights,
                                         const int8_t * hq, const float * hd,
                                         float * y, int n_used, int n_expert,
                                         int k, int n_ff, int * rc) {
    // NOTE: no fp-contract pragma here, matching the original
    // superroc_fp4_k_moe_down_weighted_rows (which has none): the
    // acc += weights*part contraction must be identical.
    const int lane = threadIdx.x & 31;
    const int sub = (int) (threadIdx.x >> 5);
    const int nwarps = (int) blockDim.x >> 5;
    const int nb = n_ff / 32;
    const int nwaves = (k + R - 1) / R;
    const int stride = (int) gridDim.x * nwarps;
    const int tsz = superroc_fp4_type_size(qtype);
    for (int w = (int) blockIdx.x * nwarps + sub; w < nwaves; w += stride) {
        float acc[R];
#pragma unroll
        for (int t = 0; t < R; ++t) acc[t] = 0.f;
        for (int s = 0; s < n_used; ++s) {
            const int id = ids[s];
            const bool ok = (id >= 0 && id < n_expert);
            if (!ok && lane == 0) {
                *rc = SUPERROC_FP4_ERR_ARG;
            }
            const uint8_t * drow[R];
#pragma unroll
            for (int t = 0; t < R; ++t) {
                const int j = w * R + t;
                const int jj = (j < k) ? j : 0;
                const size_t base = ok ? (((size_t) id * (size_t) k + (size_t) jj) * rb_ff) : 0;
                drow[t] = down + base;
            }
            float part[R];
#pragma unroll
            for (int t = 0; t < R; ++t) part[t] = 0.f;
            for (int qb = lane; qb < nb; qb += 32) {
#pragma unroll
                for (int t = 0; t < R; ++t) {
                    part[t] += ls1_dot_fp4_blk32_q8(qtype, drow[t] + (size_t) qb * (size_t) tsz,
                                            hq + (size_t) s * (size_t) n_ff + (size_t) qb * 32,
                                            hd[(size_t) s * (size_t) nb + (size_t) qb]);
                }
            }
#pragma unroll
            for (int t = 0; t < R; ++t) {
                const float p = ls1_warp_sum(part[t]);
                if (lane == 0) {
                    acc[t] += weights[s] * p;
                }
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < R; ++t) {
                const int j = w * R + t;
                if (j < k) y[j] = acc[t];
            }
        }
    }
}

// Down rows per wave (default 1 = today's kernel) and down width (default
// 8 = today's 256 threads), read once. Anything outside {2, 4} / {4, 8, 16}
// falls back to the default, so an unset or mistyped env is today's path.
// Default: R=2 with 16 warps, bit-identical
// (bitdiff 0/2304, types 100/101, layers 0+19); A4H8X down 73.6 -> 66.5 us per launch.
// SUPERROC_FP4_DOWN_ROWS_R=1 = the original kernel (8 warps unless _NW says otherwise).
static int ls1_situ_down_rows_per_wave() {
    static int v = -1;
    if (v < 0) {
        v = 2;
        const char * e = ::superroc::core::GetEnv("SUPERROC_FP4_DOWN_ROWS_R");
        if (e != nullptr && e[0] != '\0') {
            const int r = atoi(e);
            if (r == 1 || r == 2 || r == 4) v = r;
        }
    }
    return v;
}
static int ls1_situ_down_nwarps() {
    static int v = -1;
    if (v < 0) {
        v = ls1_situ_down_rows_per_wave() == 1 ? 8 : 16;
        const char * e = ::superroc::core::GetEnv("SUPERROC_FP4_DOWN_ROWS_NW");
        if (e != nullptr && e[0] != '\0') {
            const int n = atoi(e);
            if (n == 4 || n == 8 || n == 16) v = n;
        }
    }
    return v;
}

// Same partials, same warp-sum, same slot-order weighted add as
// superroc_fp4_k_moe_down_weighted_rows. For n_used <= 8 each lane adds its
// qb blocks in ascending order (qb = lane, lane+32, ...), then reduces, but
// every selected expert is loaded at one qb before the next qb starts, so the
// eight weight rows are in flight together. n_used > 8 keeps the original
// slot loop. One warp per output row; a warp may return early, there is no
// CTA barrier.
__global__ void superroc_fp4_k_moe_down_rows_mlp(int qtype, const uint8_t * down, size_t rb_ff,
                                         const int * ids, const float * weights,
                                         const int8_t * hq, const float * hd,
                                         float * y, int n_used, int n_expert,
                                         int k, int n_ff, int grid_rows, int * rc) {
    const int lane = threadIdx.x & 31;
    const int sub = (int) (threadIdx.x >> 5);
    const int nwarps = (int) blockDim.x >> 5;
    const int nb = n_ff / 32;
    const int stride = grid_rows * nwarps;
    const int tsz = superroc_fp4_type_size(qtype);
    for (int j = (int) blockIdx.x * nwarps + sub; j < k; j += stride) {
        if (n_used > 8) {
            float acc = 0.f;
            for (int s = 0; s < n_used; ++s) {
                const int id = ids[s];
                const bool ok = (id >= 0 && id < n_expert);
                if (!ok && lane == 0) {
                    *rc = SUPERROC_FP4_ERR_ARG;
                }
                const size_t base = ok ? (((size_t) id * (size_t) k + (size_t) j) * rb_ff) : 0;
                const uint8_t * drow = down + base;
                float part = 0.f;
                for (int qb = lane; qb < nb; qb += 32) {
                    part += ls1_dot_fp4_blk32_q8(qtype, drow + (size_t) qb * (size_t) tsz,
                                                hq + (size_t) s * (size_t) n_ff + (size_t) qb * 32,
                                                hd[(size_t) s * (size_t) nb + (size_t) qb]);
                }
                part = ls1_warp_sum(part);
                if (lane == 0) {
                    acc += weights[s] * part;
                }
            }
            if (lane == 0) {
                y[j] = acc;
            }
            continue;
        }
        const uint8_t * drow_l[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s < n_used) {
                const int id = ids[s];
                const bool ok = (id >= 0 && id < n_expert);
                if (!ok && lane == 0) {
                    *rc = SUPERROC_FP4_ERR_ARG;
                }
                const size_t base = ok ? (((size_t) id * (size_t) k + (size_t) j) * rb_ff) : 0;
                drow_l[s] = down + base;
            } else {
                drow_l[s] = down;
            }
        }
        float part[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            part[s] = 0.f;
        }
        const int nstep = (nb + 31) >> 5;
        for (int it = 0; it < nstep; ++it) {
            const int qb = lane + (it << 5);
            if (qb < nb) {
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    if (s < n_used) {
                        part[s] += ls1_dot_fp4_blk32_q8(
                            qtype, drow_l[s] + (size_t) qb * (size_t) tsz,
                            hq + (size_t) s * (size_t) n_ff + (size_t) qb * 32,
                            hd[(size_t) s * (size_t) nb + (size_t) qb]);
                    }
                }
            }
        }
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s < n_used) {
                const float p = ls1_warp_sum(part[s]);
                if (lane == 0) {
                    acc += weights[s] * p;
                }
            }
        }
        if (lane == 0) {
            y[j] = acc;
        }
    }
}

// The LM head: n = 157184, so one CTA per row would be 157k CTAs of 64 threads
// for a 1360-byte job each and the scheduling cost would dominate. A fixed grid
// loops over rows, the way k_gemv_wide_gs does.
__global__ void superroc_fp4_k_gemv_wide_q8_gs(int qtype, const uint8_t * W, size_t row_bytes,
                                  const int8_t * xq, const float * xd,
                                  float * y, int k, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k / 32;
    __shared__ float red[32];

    for (int row = (int) blockIdx.x; row < n; row += (int) gridDim.x) {
        const uint8_t * w = W + (size_t) row * row_bytes;
        float s = 0.f;
        for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
            s += ls1_dot_fp4_blk32_q8(qtype, w + (size_t) qb * (size_t) tsz,
                                      xq + (size_t) qb * 32, xd[qb]);
        }
        // ls1_block_sum's own barriers handle red's reuse between rows.
        s = ls1_block_sum(s, red);
        if (threadIdx.x == 0) {
            y[row] = s;
        }
    }
}

// Groups of a launch. A group that comes back for another row starts 2,048 (one column) or 8,192
// (several) rows further on, in other memory pages, and its last rows run with few groups left:
// 19,968 x 6,656 took 345 us that way, 205 GB/s, where matrices with one row to a group read at
// 224 to 235 GB/s. SUPERROC_FP4_TALL: 1 = one group to a row for any height in single-column
// launches, 2 = the same for the row pairs of a check pass, 3 = both, 0 = neither.
#define SUPERROC_FP4_LS1_GEMV_WIDE_MAX 8192
#define SUPERROC_FP4_LS1_GEMV_GS_BLOCKS 2048
static int ls1_tall() {
    static const int v = [] {
        const char * e = ::superroc::core::GetEnv("SUPERROC_FP4_TALL");
        return e != nullptr && e[0] >= '0' && e[0] <= '3' && e[1] == '\0' ? e[0] - '0' : 3;
    }();
    return v;
}
static int ls1_row_groups(int n) {
    return n <= SUPERROC_FP4_LS1_GEMV_WIDE_MAX || (ls1_tall() & 1) ? n : SUPERROC_FP4_LS1_GEMV_GS_BLOCKS;
}
static int ls1_pair_groups(int npair) {
    return npair <= SUPERROC_FP4_LS1_GEMV_WIDE_MAX || (ls1_tall() & 2) ? npair : SUPERROC_FP4_LS1_GEMV_WIDE_MAX;
}

// Matvec against an activation the caller already quantised into `slot`.
// ---------------------------------------------------------------------------
// PHASE6 selection. Variant 0 is the phase-1 CTA-per-row kernel, unchanged; variant 1
// is the warp-per-row kernel. SUPERROC_FP4_GEMV_VARIANT picks it and DEFAULTS TO 0, so a
// build with no environment set behaves exactly as it did before this phase. The
// unit test runs both and requires them to agree bit-for-bit.
// ---------------------------------------------------------------------------
// The flag is SPLIT, because its two halves are not the same claim.
//
//   SUPERROC_FP4_GEMV_DOWN  (default ON)  -- the warp-per-row grouped expert FFN. MEASURED
//       bit-identical: max_rel_diff 0, 0 differing of 2560, in all three
//       configurations. There is no numerical risk in it.
//
//   SUPERROC_FP4_GEMV_GEMV  (default OFF) -- the warp-per-row plain matvec. It regroups a
//       row's float additions (float addition is not associative), so ~60 % of
//       output elements differ in their low bits and the greedy text diverges
//       from the earlier kernel at character 194. Its error against the CPU
//       integer reference is the same ~1e-6 band as the kernel it replaces,
//       and the perplexity gates pass (step 6.1014 vs
//       batched 6.1037 on positions 4096-8191; 4096-token step 9.2905 vs batched
//       9.3094) -- but end to end it bought 0.1 % (37.90/37.95 tok/s against 37.89/37.87
//       with it off), which does not pay for changing greedy output.
static int ls1_env_on(const char * name, int dflt) {
    const char * e = ::superroc::core::GetEnv(name);
    if (e == nullptr || e[0] == '\0') {
        return dflt;
    }
    return (e[0] == '1') ? 1 : 0;
}
static int ls1_variant_down() {
    static int v = -1;
    if (v < 0) {
        v = ls1_env_on("SUPERROC_FP4_GEMV_DOWN", 1);
        if (!v && ls1_env_on("SUPERROC_FP4_GEMV_VARIANT", 0)) {
            v = 1;   // the old single switch still turns both on
        }
    }
    return v;
}
// SUPERROC_FP4_DOWN_PAIRS=0 declines the half-warp pairs down kernel
// (fp4_k_moe_down_weighted_pairs16); default on where the shape fits.
static int ls1_down_pairs16() {
    static int v = -1;
    if (v < 0) {
        v = ls1_env_on("SUPERROC_FP4_DOWN_PAIRS", 1);
    }
    return v;
}
// 0: the 64-thread situ gate and the weighted-rows down (the 6db87c9 pair).
// 1: warp situ gate for types 100/101 (Q8 stays on the interleaved 64-thread
//    gate) and the multi-expert down loop.
// 2: interleaved 64-thread situ gate for every type, plus that down loop.
// 3: mode 1's type 100/101 wave gate with mode 0's weighted-rows down.
//    Q8 experts stay on the mode 0 gate, because the wave kernel is the FP4
//    codebook walk.
// SUPERROC_FP4_MOE_WAVE set to 0, 1, 2, or 3 overrides every tensor type.
// Unset: type 100 uses mode 3, type 101 and Q8 use mode 0. The override is
// cached on the first call. superroc_fp4_moe_wave_mode() returns it, or -1
// when the choice is per type.
static int ls1_moe_wave_override() {
    static int v = -2;
    if (v == -2) {
        const char * e = ::superroc::core::GetEnv("SUPERROC_FP4_MOE_WAVE");
        if (e == nullptr || e[0] == '\0') {
            v = -1;
        } else if (e[0] == '1') {
            v = 1;
        } else if (e[0] == '2') {
            v = 2;
        } else if (e[0] == '3') {
            v = 3;
        } else {
            v = 0;
        }
    }
    return v;
}
static int ls1_moe_wave_for(int qtype) {
    const int over = ls1_moe_wave_override();
    if (over >= 0) return over;
    return qtype == SUPERROC_FP4_Q4_0_ROCMFP4 ? 3 : 0;
}
extern "C" int superroc_fp4_moe_wave_mode(void) {
    return ls1_moe_wave_override();
}
static int ls1_variant_gemv() {
    static int v = -1;
    if (v < 0) {
        v = ls1_env_on("SUPERROC_FP4_GEMV_GEMV", 0);
        if (v == 0 && ls1_env_on("SUPERROC_FP4_GEMV_VARIANT", 0)) {
            v = 1;   // the old single switch still turns both on
        }
    }
    return v;
}

static int ls1_gemv_blocks(int n, int nwarps) {
    if (nwarps <= 0) return 1;
    const int want = (n + nwarps - 1) / nwarps;
    return want < 1 ? 1 : want;
}

// Variant 1 of the plain matvec, called directly so the test can time it against
// the CTA-per-row form at the same shapes. slot must already hold the Q8_1 vector.
extern "C" int superroc_fp4_gemv_fp4_q8_rows(int qtype, const void * W, int slot, float * y,
                                      int k, int n, int block, hipStream_t stream) {
    const size_t rb = superroc_fp4_row_bytes(qtype, k);
    if (!W || !y || rb == 0 || n <= 0 || (k % 32) != 0 || block < 32) return SUPERROC_FP4_ERR_ARG;
    if (slot < 0 || slot >= SUPERROC_FP4_LS1_NSLOT) return SUPERROC_FP4_ERR_ARG;
    const int set = superroc_fp4_slots_for_stream_at(stream, __func__, (long) k, false);
    if (set < 0) return set;  // Refused: the caller declines, never waits.
    int8_t * qs = nullptr;
    float * ds = nullptr;
    if (superroc_fp4_slots_get_q8(set, slot, k, &qs, &ds) != SUPERROC_FP4_OK) return SUPERROC_FP4_ERR_ARG;
    const int nwarps = block >> 5;
    superroc_fp4_k_gemv_wide_q8_rows<<<ls1_gemv_blocks(n, nwarps), block, 0, stream>>>(
        qtype, (const uint8_t *) W, rb, qs, ds, y, k, n, 1 << 20);
    return ls1_chk("gemv rows");
}

// Quantise into an explicitly named slot, for the call sites
// that run several matvecs against ONE activation. superroc_fp4_gemv_fp4 still quantises for
// itself; this is the opt-in that lets a caller pay once.
extern "C" int superroc_fp4_act_prepare(const float * x, int k, int slot, hipStream_t stream) {
    return superroc_fp4_quant_q8(x, k, slot, stream);
}

extern "C" int superroc_fp4_gemv_fp4_q8(int qtype, const void * W, int slot,
                                 float * y, int k, int n, hipStream_t stream) {
    size_t rb = superroc_fp4_row_bytes(qtype, k);
    if (W == nullptr || y == nullptr || rb == 0 || n <= 0 || (k % 32) != 0 ||
        slot < 0 || slot >= SUPERROC_FP4_LS1_NSLOT) {
        return SUPERROC_FP4_ERR_ARG;
    }
    const int set = superroc_fp4_slots_for_stream_at(stream, __func__, (long) k, false);
    if (set < 0) return set;  // Refused: the caller declines, never waits.
    int8_t * qs = nullptr;
    float * ds = nullptr;
    if (superroc_fp4_slots_get_q8(set, slot, k, &qs, &ds) != SUPERROC_FP4_OK) {
        return SUPERROC_FP4_ERR_ARG;
    }
    if (ls1_variant_gemv() && n <= SUPERROC_FP4_LS1_GEMV_WIDE_MAX) {
        superroc_fp4_k_gemv_wide_q8_rows<<<ls1_gemv_blocks(n, 8), 256, 0, stream>>>(
            qtype, (const uint8_t *) W, rb, qs, ds, y, k, n, 1 << 20);
        return ls1_chk("gemv rows sel");
    }
    const int launched = ls1_launch_rows_q8(qtype, (const uint8_t *) W, rb, qs, ds, y, k, n, 1, stream);
    if (launched != SUPERROC_FP4_OK) return launched;
    return ls1_chk("gemv q8");
}

// Matvec that quantises the activation itself. One extra tiny kernel per call;
// the caller gets the right answer with no cooperation.
extern "C" int superroc_fp4_gemv_fp4(int qtype, const void * W, const float * x,
                              float * y, int k, int n, hipStream_t stream) {
    const int rc = superroc_fp4_quant_q8(x, k, SUPERROC_FP4_LS1_SLOT_GENERIC, stream);
    if (rc != SUPERROC_FP4_OK) {
        return rc;
    }
    return superroc_fp4_gemv_fp4_q8(qtype, W, SUPERROC_FP4_LS1_SLOT_GENERIC, y, k, n, stream);
}

// One launch for up to 6 matrices that already have their activations in slots.
// Refuses, with nothing queued, when the single-matrix entry would take the
// warp-per-row kernel: that kernel's add order is not this one's.
extern "C" int superroc_fp4_gemv_fp4_q8_list(int count, const struct superroc_fp4_gemv_list_item * items,
                                             int k, hipStream_t stream) {
    if (items == nullptr || count < 1 || count > 6 || k <= 0 || (k % 32) != 0) {
        return SUPERROC_FP4_ERR_ARG;
    }
    if (ls1_variant_gemv()) {
        return SUPERROC_FP4_ERR_ARG;
    }
    const int set = superroc_fp4_slots_for_stream_at(stream, __func__, (long) k, false);
    if (set < 0) return set;
    Ls1ListDev dev[6];
    memset(dev, 0, sizeof(dev));
    int grid = 0;
    for (int i = 0; i < count; ++i) {
        const struct superroc_fp4_gemv_list_item it = items[i];
        if (it.w == nullptr || it.y == nullptr || it.n <= 0 ||
            it.slot < 0 || it.slot >= SUPERROC_FP4_LS1_NSLOT ||
            (it.qtype != SUPERROC_FP4_Q4_0_ROCMFP4 && it.qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST)) {
            return SUPERROC_FP4_ERR_ARG;
        }
        const size_t rb = superroc_fp4_row_bytes(it.qtype, k);
        if (rb == 0) return SUPERROC_FP4_ERR_ARG;
        int8_t * qs = nullptr;
        float * ds = nullptr;
        if (superroc_fp4_slots_get_q8(set, it.slot, k, &qs, &ds) != SUPERROC_FP4_OK) {
            return SUPERROC_FP4_ERR_ARG;
        }
        const int blocks = ls1_row_groups(it.n);
        if (grid > INT_MAX - blocks) return SUPERROC_FP4_ERR_ARG;
        dev[i].W = (const uint8_t *) it.w;
        dev[i].y = it.y;
        dev[i].xq = qs;
        dev[i].xd = ds;
        dev[i].row_bytes = (unsigned long long) rb;
        dev[i].n = it.n;
        dev[i].blocks = blocks;
        dev[i].qtype = it.qtype;
        dev[i].tsz = superroc_fp4_type_size(it.qtype);
        grid += blocks;
    }
    superroc_fp4_k_gemv_q8_list<<<grid, 64, 0, stream>>>(dev[0], dev[1], dev[2], dev[3], dev[4], dev[5], count, k);
    return ls1_chk("gemv q8 list");
}

namespace {

struct Ls1ListCaseMat {
    int qtype;
    int n;
    int slot;
    int x_id;
};

static int ls1_list_fail(const char * name, const char * why, int extra) {
    fprintf(stdout, "INKPROJ_L1 FAIL case=%s %s extra=%d\n", name, why, extra);
    fflush(stdout);
    return 1;
}

static int ls1_list_run_case(const char * name, int k, int nmat, const Ls1ListCaseMat * mats,
                             int nx, int * compared) {
    if (nmat < 1 || nmat > 4 || nx < 1 || nx > 2 || k <= 0 || (k % 32) != 0) {
        return ls1_list_fail(name, "arg", 0);
    }
    float * hx[2] = {nullptr, nullptr};
    uint8_t * hw[4] = {nullptr, nullptr, nullptr, nullptr};
    float * href[4] = {nullptr, nullptr, nullptr, nullptr};
    float * hgot[4] = {nullptr, nullptr, nullptr, nullptr};
    float * dx[2] = {nullptr, nullptr};
    uint8_t * dw[4] = {nullptr, nullptr, nullptr, nullptr};
    float * yref[4] = {nullptr, nullptr, nullptr, nullptr};
    float * ygot[4] = {nullptr, nullptr, nullptr, nullptr};
    int rc = 1;
    unsigned seed = 20261122u + (unsigned) k * 16u + (unsigned) nmat;
    auto next = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return seed;
    };
    for (int x = 0; x < nx; ++x) {
        hx[x] = (float *) malloc((size_t) k * sizeof(float));
        if (hx[x] == nullptr || hipMalloc(&dx[x], (size_t) k * sizeof(float)) != hipSuccess) {
            rc = ls1_list_fail(name, "alloc x", x);
            goto done;
        }
        for (int i = 0; i < k; ++i) {
            const int mag = (int) (next() % 2001u) - 1000;
            hx[x][i] = (float) mag / 64.f;
        }
        if (hipMemcpy(dx[x], hx[x], (size_t) k * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
            rc = ls1_list_fail(name, "copy x", x);
            goto done;
        }
    }
    for (int m = 0; m < nmat; ++m) {
        const size_t rb = superroc_fp4_row_bytes(mats[m].qtype, k);
        const size_t bytes = rb * (size_t) mats[m].n;
        if (rb == 0 || mats[m].n <= 0) {
            rc = ls1_list_fail(name, "shape", m);
            goto done;
        }
        hw[m] = (uint8_t *) malloc(bytes);
        href[m] = (float *) malloc((size_t) mats[m].n * sizeof(float));
        hgot[m] = (float *) malloc((size_t) mats[m].n * sizeof(float));
        if (hw[m] == nullptr || href[m] == nullptr || hgot[m] == nullptr ||
            hipMalloc(&dw[m], bytes) != hipSuccess ||
            hipMalloc(&yref[m], (size_t) mats[m].n * sizeof(float)) != hipSuccess ||
            hipMalloc(&ygot[m], (size_t) mats[m].n * sizeof(float)) != hipSuccess) {
            rc = ls1_list_fail(name, "alloc w", m);
            goto done;
        }
        for (size_t b = 0; b < bytes; ++b) {
            hw[m][b] = (uint8_t) (next() & 0xffu);
        }
        if (hipMemcpy(dw[m], hw[m], bytes, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemset(yref[m], 0, (size_t) mats[m].n * sizeof(float)) != hipSuccess ||
            hipMemset(ygot[m], 0, (size_t) mats[m].n * sizeof(float)) != hipSuccess) {
            rc = ls1_list_fail(name, "copy w", m);
            goto done;
        }
    }
    {
        int seen_slot[5];
        for (int s = 0; s < 5; ++s) seen_slot[s] = 0;
        for (int m = 0; m < nmat; ++m) {
            const int slot = mats[m].slot;
            if (slot < 0 || slot >= 5 || mats[m].x_id < 0 || mats[m].x_id >= nx) {
                rc = ls1_list_fail(name, "slot", m);
                goto done;
            }
            if (seen_slot[slot]) continue;
            seen_slot[slot] = 1;
            const int qrc = superroc_fp4_quant_q8(dx[mats[m].x_id], k, slot, nullptr);
            if (qrc != SUPERROC_FP4_OK) {
                rc = ls1_list_fail(name, "quant", qrc);
                goto done;
            }
        }
        for (int m = 0; m < nmat; ++m) {
            const int grc = superroc_fp4_gemv_fp4_q8(mats[m].qtype, dw[m], mats[m].slot, yref[m], k,
                                                     mats[m].n, nullptr);
            if (grc != SUPERROC_FP4_OK) {
                rc = ls1_list_fail(name, "single", grc);
                goto done;
            }
        }
        struct superroc_fp4_gemv_list_item items[4];
        memset(items, 0, sizeof(items));
        for (int m = 0; m < nmat; ++m) {
            items[m].qtype = mats[m].qtype;
            items[m].w = dw[m];
            items[m].slot = mats[m].slot;
            items[m].y = ygot[m];
            items[m].n = mats[m].n;
        }
        const int lrc = superroc_fp4_gemv_fp4_q8_list(nmat, items, k, nullptr);
        if (lrc != SUPERROC_FP4_OK) {
            rc = ls1_list_fail(name, "list", lrc);
            goto done;
        }
        if (hipDeviceSynchronize() != hipSuccess) {
            rc = ls1_list_fail(name, "sync", 0);
            goto done;
        }
        for (int m = 0; m < nmat; ++m) {
            const size_t nbytes = (size_t) mats[m].n * sizeof(float);
            if (hipMemcpy(href[m], yref[m], nbytes, hipMemcpyDeviceToHost) != hipSuccess ||
                hipMemcpy(hgot[m], ygot[m], nbytes, hipMemcpyDeviceToHost) != hipSuccess) {
                rc = ls1_list_fail(name, "d2h", m);
                goto done;
            }
            if (memcmp(href[m], hgot[m], nbytes) != 0) {
                int first = -1;
                for (int r = 0; r < mats[m].n; ++r) {
                    if (memcmp(&href[m][r], &hgot[m][r], sizeof(float)) != 0) {
                        first = r;
                        break;
                    }
                }
                unsigned uref = 0;
                unsigned ugot = 0;
                if (first >= 0) {
                    memcpy(&uref, &href[m][first], sizeof(uref));
                    memcpy(&ugot, &hgot[m][first], sizeof(ugot));
                }
                fprintf(stdout,
                        "INKPROJ_L1 FAIL case=%s memcmp mat=%d n=%d first=%d ref_bits=%08x got_bits=%08x\n",
                        name, m, mats[m].n, first, uref, ugot);
                fflush(stdout);
                rc = 1;
                goto done;
            }
            *compared += mats[m].n;
        }
    }
    rc = 0;
done:
    for (int x = 0; x < 2; ++x) {
        free(hx[x]);
        if (dx[x] != nullptr) hipFree(dx[x]);
    }
    for (int m = 0; m < 4; ++m) {
        free(hw[m]);
        free(href[m]);
        free(hgot[m]);
        if (dw[m] != nullptr) hipFree(dw[m]);
        if (yref[m] != nullptr) hipFree(yref[m]);
        if (ygot[m] != nullptr) hipFree(ygot[m]);
    }
    return rc;
}

}  // namespace

extern "C" int superroc_fp4_gemv_fp4_q8_list_check(void) {
    int compared = 0;
    const int q100 = SUPERROC_FP4_Q4_0_ROCMFP4;
    const int q101 = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
    const Ls1ListCaseMat c1[] = {{q100, 3, 4, 0}, {q100, 5, 4, 0}};
    const Ls1ListCaseMat c2[] = {{q100, 4, 4, 0}, {q100, 7, 4, 0}, {q101, 4, 4, 0}};
    const Ls1ListCaseMat c3[] = {{q100, 8, 1, 0}, {q100, 8, 2, 1}};
    const Ls1ListCaseMat c4[] = {{q100, 8193, 4, 0}, {q100, 64, 4, 0}};
    const Ls1ListCaseMat c5[] = {{q101, 1, 4, 0}, {q101, 2, 4, 0}, {q101, 3, 4, 0}, {q101, 9, 4, 0}};
    if (ls1_list_run_case("cta2", 128, 2, c1, 1, &compared) != 0) return 1;
    if (ls1_list_run_case("mix3", 256, 3, c2, 1, &compared) != 0) return 1;
    if (ls1_list_run_case("slots2", 128, 2, c3, 2, &compared) != 0) return 1;
    if (ls1_list_run_case("gs", 32, 2, c4, 1, &compared) != 0) return 1;
    if (ls1_list_run_case("four", 64, 4, c5, 1, &compared) != 0) return 1;
    fprintf(stdout, "INKPROJ_L1 cases=5 memcmp_fail=0 floats=%d\n", compared);
    fflush(stdout);
    return 0;
}

// Copy a slot's quantised activation back to the host. Test-only: it exists so
// tools/superroc_fp4_gemv_q8_test.cpp can tell a wrong quantisation from a wrong dot
// without having to guess which one it is looking at.
extern "C" int superroc_fp4_q8_peek_set(int set, int slot, int8_t * qs_out, float * ds_out, int k) {
    int8_t * qs = nullptr;
    float * ds = nullptr;
    {
        SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
        std::lock_guard<std::mutex> lk(mgr.mu);
        if (set < 0 || (size_t) set >= mgr.sets.size()) return SUPERROC_FP4_ERR_ARG;
        SuperROCFp4SlotSet & S = mgr.sets[(size_t) set];
        if (slot < 0 || slot >= SUPERROC_FP4_LS1_NSLOT || k <= 0 || S.qs[slot] == nullptr ||
            S.cap[slot] < k) {
            return SUPERROC_FP4_ERR_ARG;
        }
        qs = S.qs[slot];
        ds = S.ds[slot];
    }
    hipError_t e = hipMemcpy(qs_out, qs, (size_t) k, hipMemcpyDeviceToHost);
    if (e != hipSuccess) return SUPERROC_FP4_ERR_HIP;
    e = hipMemcpy(ds_out, ds, (size_t) (k / 32) * sizeof(float), hipMemcpyDeviceToHost);
    return e == hipSuccess ? SUPERROC_FP4_OK : SUPERROC_FP4_ERR_HIP;
}

extern "C" int superroc_fp4_q8_peek(int slot, int8_t * qs_out, float * ds_out, int k) {
    return superroc_fp4_q8_peek_set(0, slot, qs_out, ds_out, k);
}

// ---------------------------------------------------------------------------
// Exhaustively check that the perm codebook above really is
// superroc_fp4_rocmfp4_code, for all 65536 four-nibble words. Returns the number of
// byte lanes that disagree; 0 means the table is a faithful transcription. This
// is the one piece of the integer path that cannot be checked by comparing
// against a float reference, because a wrong code permutes the products instead
// of scaling them, and a float reference would just look like quantisation noise.
// (It is also the check that caught a 2x error in an earlier revision of this
// file, which a float comparison would have read as ordinary quantisation noise.)
// ---------------------------------------------------------------------------
__global__ void superroc_fp4_k_cb_selftest(int * bad) {
    const int w = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= 65536) {
        return;
    }
    const int2 v = ls1_fp4_codebook16(w);
    const int8_t * o = (const int8_t *) &v;
    const uint8_t * qb = (const uint8_t *) &w;
    int local = 0;
    for (int i = 0; i < 4; ++i) {
        // lane i of .x is the LOW nibble of byte i, which is element i of the block;
        // lane i of .y is the HIGH nibble of byte i, which is element 16 + i.
        if ((int) o[i] != superroc_fp4_rocmfp4_code(qb[i] & 0x0fu)) local++;
        if ((int) o[4 + i] != superroc_fp4_rocmfp4_code(qb[i] >> 4)) local++;
    }
    if (local != 0) {
        atomicAdd(bad, local);
    }
}

extern "C" int superroc_fp4_gemv_q8_codebook_check(void) {
    int * d_bad = nullptr;
    if (hipMalloc(&d_bad, sizeof(int)) != hipSuccess) {
        return -1;
    }
    hipMemset(d_bad, 0, sizeof(int));
    superroc_fp4_k_cb_selftest<<<65536 / 256, 256, 0, (hipStream_t) nullptr>>>(d_bad);
    int bad = -1;
    if (hipDeviceSynchronize() != hipSuccess || hipMemcpy(&bad, d_bad, sizeof(int),
                                                         hipMemcpyDeviceToHost) != hipSuccess) {
        bad = -1;
    }
    hipFree(d_bad);
    return bad;
}
// ---------------------------------------------------------------------------
// Grouped, device-routed expert FFN.
//
// The per-expert host loop this replaces did, per MoE layer, two blocking D2H copies of
// the router's 8 ids and 8 weights -- 40 GPU syncs per token -- and then roughly 56 kernel
// launches, ~2,240 of them per token across the 40 MoE layers, each a full round trip
// through the scheduler for about 1.3 MB of work.
//
// This is three launches per layer and zero syncs:
//
//   1. superroc_fp4_k_moe_gate_up_swiglu -- one CTA per (selected expert slot, output row). The CTA
//      reads its slot's id from DEVICE memory, dots the gate row and the up row against
//      the ONE quantisation of the FFN input, and fuses SwiGLU into its epilogue.
//   2. superroc_fp4_k_q8_1_quant over hs -- the down projection needs Q8_1, and a 32-value group's
//      scale spans 32 different CTAs of step 1, so it cannot be formed there.
//   3. superroc_fp4_k_moe_down_weighted -- one CTA per output row, looping the n_used slots IN SLOT
//      ORDER and accumulating in a register: the weighted sum is in a fixed order every
//      run, with no float atomics and no dependence on scheduling.
//
// One quantisation of the FFN input serves every expert and the weight bytes read are
// unchanged: 8 experts x (2 x 768 x 2560 + 2560 x 768) values per layer, the same 25 MB,
// now in three launches instead of ~56.
// ---------------------------------------------------------------------------
__global__ void superroc_fp4_k_moe_gate_up_swiglu(int qtype, const uint8_t * gate, const uint8_t * up,
                                     size_t rb_k, const int * ids,
                                     const int8_t * xq, const float * xd,
                                     float * hs, float limit,
                                     int n_ff, int n_expert, int k, int * rc) {
    // One flat grid over (slot, row) rather than a 2D one, so the slot stays in the same
    // expression as the row. The division is once per CTA on ~6k CTAs.
    const int r = (int) blockIdx.x;
    const int s = r / n_ff;                  // which selected expert
    const int j = r - s * n_ff;              // output row inside that expert
    __shared__ float red[32];

    // Every thread reads the same ids[s], so `ok` is uniform across the CTA and every
    // thread reaches both barriers inside ls1_block_sum. A bad id still dots a real (if
    // meaningless) row rather than returning, because a divergent return around a
    // __syncthreads is a hang, and the status is reported through *rc instead.
    const int id = ids[s];
    const bool ok = (id >= 0 && id < n_expert);
    if (!ok && threadIdx.x == 0) {
        *rc = SUPERROC_FP4_ERR_ARG;
    }
    const size_t base = ok ? (((size_t) id * (size_t) n_ff + (size_t) j) * rb_k) : 0;

    const float g = ls1_block_sum(ls1_dot_row_q8(qtype, gate + base, xq, xd, k), red);
    const float u = ls1_block_sum(ls1_dot_row_q8(qtype, up + base, xq, xd, k), red);
    if (threadIdx.x == 0) {
        hs[(size_t) s * (size_t) n_ff + (size_t) j] = superroc_fp4_swiglu_elem(g, u, limit);
    }
}

// superroc_fp4_k_moe_gate_up_swiglu with the MOE_H Q8_1 quant folded in. Each
// CTA writes its hs value exactly as the kernel above, then bumps the counter
// of its 32-value quant group (hs index r = blockIdx.x, group r / 32). The CTA
// that completes a group resets the counter and quantises the group with
// superroc_fp4_q8_1_quant_block, the body of superroc_fp4_k_q8_1_quant, over
// the 32 values read back at device scope. Same hs, same qs and ds as the
// gate/up launch followed by the quant launch. nn % 32 == 0 and
// nn / 32 <= kLs1FoldGroups are required (the launcher checks).
constexpr int kLs1FoldGroups = 4096;
__device__ unsigned int ls1_swiglu_fold_count[kLs1FoldGroups];

__global__ void superroc_fp4_k_moe_gate_up_swiglu_fold(
        int qtype, const uint8_t * gate, const uint8_t * up, size_t rb_k,
        const int * ids, const int8_t * xq, const float * xd, float * hs,
        float limit, int n_ff, int n_expert, int k, int * rc,
        int8_t * hq, float * hd) {
    const int r = (int) blockIdx.x;
    const int s = r / n_ff;                  // which selected expert
    const int j = r - s * n_ff;              // output row inside that expert
    __shared__ float red[32];

    const int id = ids[s];
    const bool ok = (id >= 0 && id < n_expert);
    if (!ok && threadIdx.x == 0) {
        *rc = SUPERROC_FP4_ERR_ARG;
    }
    const size_t base =
        ok ? (((size_t) id * (size_t) n_ff + (size_t) j) * rb_k) : 0;

    const float g =
        ls1_block_sum(ls1_dot_row_q8(qtype, gate + base, xq, xd, k), red);
    const float u =
        ls1_block_sum(ls1_dot_row_q8(qtype, up + base, xq, xd, k), red);
    if (threadIdx.x != 0) {
        return;
    }
    hs[(size_t) s * (size_t) n_ff + (size_t) j] =
        superroc_fp4_swiglu_elem(g, u, limit);
    __threadfence();
    const int grp = r >> 5;
    const unsigned int old = atomicAdd(&ls1_swiglu_fold_count[grp], 1U);
    if (old != 31U) {
        return;
    }
    ls1_swiglu_fold_count[grp] = 0U;
    __threadfence();
    float v[32];
    for (int t = 0; t < 32; ++t) {
        v[t] = __hip_atomic_load(hs + (size_t) grp * 32 + t, __ATOMIC_RELAXED,
                                 __HIP_MEMORY_SCOPE_AGENT);
    }
    superroc_fp4_q8_1_quant_block(v, hq + (size_t) grp * 32, hd + grp, 0);
}

// SITU element (Inkling MoE): beta*tanh(g/beta)*sigmoid(g) * (lb > 0 ? lb*tanh(u/lb) : u).
// Kept here (not in superroc_fp4_quant.hpp) because only this TU's merged
// gate_up kernels use it; nothing else in the tree may change numerics.
__device__ __forceinline__ float superroc_fp4_situ_elem(float g, float u, float beta, float lb) {
    const float s = 1.0f / (1.0f + expf(-g));
    const float a = beta * tanhf(g / beta);
    const float v = (lb > 0.0f) ? lb * tanhf(u / lb) : u;
    return a * s * v;
}

// Merged gate_up + SITU for ONE token: the swiglu kernel with one pointer.
// gate base ((id*expert_rows + j)*rb_k), up base ((id*expert_rows + n_ff + j)*rb_k),
// expert_rows = 2*n_ff. Same dot order and reductions as the swiglu kernel.
__global__ void superroc_fp4_k_moe_gate_up_situ(int qtype, const uint8_t * gate_up, size_t rb_k,
                                    const int * ids,
                                    const int8_t * xq, const float * xd,
                                    float * hs, float beta, float lb,
                                    int n_ff, int expert_rows, int n_expert, int k, int * rc) {
    const int r = (int) blockIdx.x;
    const int s = r / n_ff;                  // which selected expert
    const int j = r - s * n_ff;              // output row inside that expert
    __shared__ float red[32];

    // Same barrier contract as the swiglu kernel: every thread reaches both
    // barriers inside ls1_block_sum, so a bad id dots a real row and the
    // status is reported through *rc instead of returning.
    const int id = ids[s];
    const bool ok = (id >= 0 && id < n_expert);
    if (!ok && threadIdx.x == 0) {
        *rc = SUPERROC_FP4_ERR_ARG;
    }
    const size_t gbase = ok ? (((size_t) id * (size_t) expert_rows + (size_t) j) * rb_k) : 0;
    const size_t ubase = ok ? (((size_t) id * (size_t) expert_rows + (size_t) n_ff + (size_t) j) * rb_k) : 0;

    const float g = ls1_block_sum(ls1_dot_row_q8(qtype, gate_up + gbase, xq, xd, k), red);
    const float u = ls1_block_sum(ls1_dot_row_q8(qtype, gate_up + ubase, xq, xd, k), red);
    if (threadIdx.x == 0) {
        hs[(size_t) s * (size_t) n_ff + (size_t) j] = superroc_fp4_situ_elem(g, u, beta, lb);
    }
}

__global__ void superroc_fp4_k_moe_down_weighted(int qtype, const uint8_t * down, size_t rb_ff,
                                    const int * ids, const float * weights,
                                    const int8_t * hq, const float * hd,
                                    float * y, int n_used, int n_expert,
                                    int k, int n_ff, int * rc) {
    const int j = (int) blockIdx.x;          // output row of the down projection
    __shared__ float red[32];
    float acc = 0.f;
    // Fixed slot order: this is what makes the sum deterministic. Do NOT reorder this loop
    // and do NOT replace acc with an atomicAdd -- both silently make the result depend on
    // which CTA wins, which is the property this path exists to have.
    for (int s = 0; s < n_used; ++s) {
        const int id = ids[s];
        const bool ok = (id >= 0 && id < n_expert);
        if (!ok && threadIdx.x == 0) {
            *rc = SUPERROC_FP4_ERR_ARG;
        }
        const size_t base = ok ? (((size_t) id * (size_t) k + (size_t) j) * rb_ff) : 0;
        const float part = ls1_block_sum(ls1_dot_row_q8(qtype, down + base,
                                                         hq + (size_t) s * (size_t) n_ff,
                                                         hd + (size_t) s * (size_t) (n_ff / 32),
                                                         n_ff),
                                          red);
        if (threadIdx.x == 0) {
            acc += weights[s] * part;
        }
    }
    if (threadIdx.x == 0) {
        y[j] = acc;
    }
}

// moebatch: superroc_fp4_k_moe_gate_up_swiglu with the row folded into the flat grid, so all rows of a layer share one launch. Same dots, same
// reduction, so every output is bit-identical to the one-row kernel.
__global__ void superroc_fp4_k_moe_gate_up_swiglu_batch(int qtype, const uint8_t * gate, const uint8_t * up,
                                     size_t rb_k, const int * ids,
                                     const int8_t * xq, const float * xd,
                                     float * hs, float limit,
                                     int n_ff, int n_used, int n_expert, int k, int * rc) {
    const int per_row = n_used * n_ff;
    const int t = (int) blockIdx.x / per_row;       // which row
    const int r = (int) blockIdx.x - t * per_row;
    const int s = r / n_ff;                         // which selected expert
    const int j = r - s * n_ff;                     // output row inside that expert
    __shared__ float red[32];
    const int id = ids[t * n_used + s];
    const bool ok = (id >= 0 && id < n_expert);
    if (!ok && threadIdx.x == 0) {
        *rc = SUPERROC_FP4_ERR_ARG;
    }
    const size_t base = ok ? (((size_t) id * (size_t) n_ff + (size_t) j) * rb_k) : 0;
    const int8_t * xq_t = xq + (size_t) t * (size_t) k;
    const float * xd_t = xd + (size_t) t * (size_t) (k / 32);
    const float g = ls1_block_sum(ls1_dot_row_q8(qtype, gate + base, xq_t, xd_t, k), red);
    const float u = ls1_block_sum(ls1_dot_row_q8(qtype, up + base, xq_t, xd_t, k), red);
    if (threadIdx.x == 0) {
        hs[(size_t) t * (size_t) per_row + (size_t) r] = superroc_fp4_swiglu_elem(g, u, limit);
    }
}

// moebatch: superroc_fp4_k_moe_gate_up_situ with the row folded into the flat grid. Same dots,
// same reduction, so every output is bit-identical to the one-row kernel.
__global__ void superroc_fp4_k_moe_gate_up_situ_batch(int qtype, const uint8_t * gate_up, size_t rb_k,
                                     const int * ids,
                                     const int8_t * xq, const float * xd,
                                     float * hs, float beta, float lb,
                                     int n_ff, int expert_rows, int n_used, int n_expert, int k, int * rc) {
    const int per_row = n_used * n_ff;
    const int t = (int) blockIdx.x / per_row;       // which row
    const int r = (int) blockIdx.x - t * per_row;
    const int s = r / n_ff;                         // which selected expert
    const int j = r - s * n_ff;                     // output row inside that expert
    __shared__ float red[32];
    const int id = ids[t * n_used + s];
    const bool ok = (id >= 0 && id < n_expert);
    if (!ok && threadIdx.x == 0) {
        *rc = SUPERROC_FP4_ERR_ARG;
    }
    const size_t gbase = ok ? (((size_t) id * (size_t) expert_rows + (size_t) j) * rb_k) : 0;
    const size_t ubase = ok ? (((size_t) id * (size_t) expert_rows + (size_t) n_ff + (size_t) j) * rb_k) : 0;
    const int8_t * xq_t = xq + (size_t) t * (size_t) k;
    const float * xd_t = xd + (size_t) t * (size_t) (k / 32);
    const float g = ls1_block_sum(ls1_dot_row_q8(qtype, gate_up + gbase, xq_t, xd_t, k), red);
    const float u = ls1_block_sum(ls1_dot_row_q8(qtype, gate_up + ubase, xq_t, xd_t, k), red);
    if (threadIdx.x == 0) {
        hs[(size_t) t * (size_t) per_row + (size_t) r] = superroc_fp4_situ_elem(g, u, beta, lb);
    }
}

// moebatch: superroc_fp4_k_moe_down_weighted_rows over rows * k outputs in one launch. One warp per output, slots in slot order; bit-identical.
__global__ void superroc_fp4_k_moe_down_weighted_rows_batch(int qtype, const uint8_t * down, size_t rb_ff,
                                         const int * ids, const float * weights,
                                         const int8_t * hq, const float * hd,
                                         float * y, int rows, int n_used, int n_expert,
                                         int k, int n_ff, int * rc) {
    const int lane = threadIdx.x & 31;
    const int sub = (int) (threadIdx.x >> 5);
    const int nwarps = (int) blockDim.x >> 5;
    const int nb = n_ff / 32;
    const int jt = (int) blockIdx.x * nwarps + sub;
    if (jt >= rows * k) {
        return;
    }
    const int t = jt / k;
    const int j = jt - t * k;
    const int * ids_t = ids + (size_t) t * (size_t) n_used;
    const float * weights_t = weights + (size_t) t * (size_t) n_used;
    const size_t h0 = (size_t) t * (size_t) n_used;
    float acc = 0.f;
    for (int s = 0; s < n_used; ++s) {
        const int id = ids_t[s];
        const bool ok = (id >= 0 && id < n_expert);
        if (!ok && lane == 0) {
            *rc = SUPERROC_FP4_ERR_ARG;
        }
        const size_t base = ok ? (((size_t) id * (size_t) k + (size_t) j) * rb_ff) : 0;
        const uint8_t * drow = down + base;
        const size_t hs_slot = h0 + (size_t) s;
        float part = 0.f;
        for (int qb = lane; qb < nb; qb += 32) {
            part += ls1_dot_fp4_blk32_q8(qtype, drow + (size_t) qb * (size_t) superroc_fp4_type_size(qtype),
                                        hq + hs_slot * (size_t) n_ff + (size_t) qb * 32,
                                        hd[hs_slot * (size_t) nb + (size_t) qb]);
        }
        part = ls1_warp_sum(part);
        if (lane == 0) {
            acc += weights_t[s] * part;
        }
    }
    if (lane == 0) {
        y[jt] = acc;
    }
}

// superroc_fp4_k_moe_gate_up_swiglu_batch with the Q8_1 copy of its output folded in as in
// superroc_fp4_k_moe_gate_up_swiglu_fold: the CTA that completes a 32-value group quantises it. Same values,
// codes and scales as the batch launch and the quant launch behind it.
__global__ void superroc_fp4_k_moe_gate_up_swiglu_batch_fold(int qtype, const uint8_t * gate, const uint8_t * up,
                                     size_t rb_k, const int * ids,
                                     const int8_t * xq, const float * xd,
                                     float * hs, float limit,
                                     int n_ff, int n_used, int n_expert, int k, int * rc,
                                     int8_t * hq, float * hd) {
    const int per_row = n_used * n_ff;
    const int b = (int) blockIdx.x;
    const int t = b / per_row;                      // which row
    const int r = b - t * per_row;
    const int s = r / n_ff;                         // which selected expert
    const int j = r - s * n_ff;                     // output row inside that expert
    __shared__ float red[32];
    const int id = ids[t * n_used + s];
    const bool ok = (id >= 0 && id < n_expert);
    if (!ok && threadIdx.x == 0) {
        *rc = SUPERROC_FP4_ERR_ARG;
    }
    const size_t base = ok ? (((size_t) id * (size_t) n_ff + (size_t) j) * rb_k) : 0;
    const int8_t * xq_t = xq + (size_t) t * (size_t) k;
    const float * xd_t = xd + (size_t) t * (size_t) (k / 32);
    const float g = ls1_block_sum(ls1_dot_row_q8(qtype, gate + base, xq_t, xd_t, k), red);
    const float u = ls1_block_sum(ls1_dot_row_q8(qtype, up + base, xq_t, xd_t, k), red);
    if (threadIdx.x != 0) {
        return;
    }
    hs[b] = superroc_fp4_swiglu_elem(g, u, limit);
    __threadfence();
    const int grp = b >> 5;
    const unsigned int old = atomicAdd(&ls1_swiglu_fold_count[grp], 1U);
    if (old != 31U) {
        return;
    }
    ls1_swiglu_fold_count[grp] = 0U;
    __threadfence();
    float v[32];
    for (int i = 0; i < 32; ++i) {
        v[i] = __hip_atomic_load(hs + (size_t) grp * 32 + i, __ATOMIC_RELAXED,
                                 __HIP_MEMORY_SCOPE_AGENT);
    }
    superroc_fp4_q8_1_quant_block(v, hq + (size_t) grp * 32, hd + grp, 0);
}

// The end of a mixture layer in one launch, for kRows rows of a reply step: the weighted down projection of
// every row's experts, the shared expert's Q8_0 down projection, hidden += routed + shared and the RMSNorm that the
// next layer reads. Blocks [0, kRows * down_blocks) run the body of fp4_k_moe_down_weighted_pairs16 on row
// blockIdx.x / down_blocks; the rest run its side matvec, each weight row read once for all rows. The block that
// finishes last adds and norms with the arithmetic of the one-row kernels, so every output is bit-identical to the
// separate launches. Launches of it must not overlap: they share one counter.
__device__ unsigned int ls1_down_rows_norm_count = 0U;

template <int kRows>
__global__ void superroc_fp4_k_moe_down_rows_side_norm(
        int qtype, const uint8_t * down, size_t rb_ff, const int * ids,
        const float * weights, const int8_t * hq, const float * hd, float * y,
        int n_used, int n_expert, int k, int n_ff, int * rc, int down_blocks,
        const void * __restrict__ side_a, const float * __restrict__ side_x,
        float * __restrict__ side_y, int side_k,
        superroc::hip::rows_epilogue::AddNorm norm) {
    const int lane = threadIdx.x & 31;
    const int sub = (int) (threadIdx.x >> 5);
    const int nwarps = (int) blockDim.x >> 5;
    if ((int) blockIdx.x < kRows * down_blocks) {
        const int t = (int) blockIdx.x / down_blocks;
        const int pair = ((int) blockIdx.x - t * down_blocks) * nwarps + sub;
        const int nb = 16;  // n_ff / 32 == 16, guaranteed by the launcher
        const int qb = lane & 15;
        const int j = pair * 2 + (lane >> 4);
        const int tsz = superroc_fp4_type_size(qtype);
        if (pair * 2 < k) {
            float acc = 0.f;
            for (int s = 0; s < n_used; ++s) {
                const int slot = t * n_used + s;
                const int id = ids[slot];
                const bool ok = (id >= 0 && id < n_expert);
                if (!ok && lane == 0) {
                    *rc = SUPERROC_FP4_ERR_ARG;
                }
                const size_t base =
                    ok ? (((size_t) id * (size_t) k + (size_t) j) * rb_ff) : 0;
                const uint8_t * drow = down + base;
                float part = ls1_dot_fp4_blk32_q8(
                    qtype, drow + (size_t) qb * (size_t) tsz,
                    hq + (size_t) slot * (size_t) n_ff + (size_t) qb * 32,
                    hd[(size_t) slot * (size_t) nb + (size_t) qb]);
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    part += __shfl_down(part, off);
                }
                if (qb == 0) {
                    acc += weights[slot] * part;
                }
            }
            if (qb == 0) {
                y[(size_t) t * (size_t) k + (size_t) j] = acc;
            }
        }
    } else {
        const int pair = ((int) blockIdx.x - kRows * down_blocks) * nwarps + sub;
        const int m0 = pair * 2;
        if (m0 < k) {
            const int num_blocks = side_k / 32;
            const auto * row0 = static_cast<const ls1_q8_0_blk *>(side_a) +
                                (size_t) m0 * (size_t) num_blocks;
            const auto * row1 = row0 + num_blocks;
            float sum0[kRows] = {};
            float sum1[kRows] = {};
            for (int b = lane; b < num_blocks; b += 32) {
                const ls1_q8_0_blk w0 = row0[b];
                const ls1_q8_0_blk w1 = row1[b];
                const float d0 = __half2float(w0.d);
                const float d1 = __half2float(w1.d);
#pragma unroll
                for (int t = 0; t < kRows; ++t) {
                    const float * xb = side_x + (size_t) t * (size_t) side_k + (size_t) b * 32;
                    float dot0 = 0.0F;
                    float dot1 = 0.0F;
#pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        dot0 += static_cast<float>(w0.qs[i]) * xb[i];
                        dot1 += static_cast<float>(w1.qs[i]) * xb[i];
                    }
                    sum0[t] += d0 * dot0;
                    sum1[t] += d1 * dot1;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                for (int t = 0; t < kRows; ++t) {
                    sum0[t] += __shfl_xor(sum0[t], off);
                    sum1[t] += __shfl_xor(sum1[t], off);
                }
            }
            if (lane == 0) {
#pragma unroll
                for (int t = 0; t < kRows; ++t) {
                    float * const o = side_y + (size_t) t * (size_t) k + (size_t) m0;
                    o[0] = sum0[t];
                    o[1] = sum1[t];
                }
            }
        }
    }
    __threadfence();
    if (!superroc::hip::rows_epilogue::FinishedLast(&ls1_down_rows_norm_count, gridDim.x)) {
        return;
    }
    superroc::hip::rows_epilogue::RunAddNorm<kRows, 256>(norm, y, side_y);
}

// one record per distinct routed expert of a verify round, first-seen order:
// id | cnt << 16 | f0 << 24 | f1 << 32 | f2 << 40 | f3 << 48, with f = row * n_used + slot. rec[0] holds the record count.
__global__ void superroc_fp4_k_moe_group_small(const int * ids, int n_slots, int n_expert,
                                           unsigned long long * rec, int * rc) {
    __shared__ int s_ids[64];
    __shared__ unsigned long long s_rec[65];
    const int tid = (int) threadIdx.x;
    if (tid < n_slots) {
        s_ids[tid] = ids[tid];
    }
    __syncthreads();
    if (tid == 0) {
        int n = 0;
        for (int f = 0; f < n_slots; ++f) {
            int id = s_ids[f];
            if (id < 0 || id >= n_expert) {
                *rc = SUPERROC_FP4_ERR_ARG;
                id = 0;
            }
            // A record holds 4 fan-out slots; only a record with room takes a
            // fifth occurrence, so the overflow drops no slot. A round is at
            // most 8 rows of 8 used experts, so f fits its byte, and rec is
            // sized 65 for 64 slots, so the record count cannot overflow.
            int g = -1;
            for (int i = 0; i < n; ++i) {
                const unsigned long long ri = s_rec[i + 1];
                if ((int) (ri & 0xffffULL) == id &&
                    (int) ((ri >> 16) & 0xffULL) < 4) {
                    g = i;
                    break;
                }
            }
            if (g < 0) {
                g = n++;
                s_rec[g + 1] = (unsigned long long) id;
            }
            const unsigned long long r = s_rec[g + 1];
            const int c = (int) ((r >> 16) & 0xffULL);
            s_rec[g + 1] = (r & ~(0xffULL << 16)) | ((unsigned long long) (c + 1) << 16) |
                           ((unsigned long long) f << (24 + 8 * c));
        }
        s_rec[0] = (unsigned long long) n;
    }
    __syncthreads();
    if (tid < 65) {
        rec[tid] = s_rec[tid];
    }
}

// gate + up + SwiGLU for every routed slot and the shared expert in one launch, each weight row read once. Per output the thread-level dot order, the warp
// sum and the (0.f + r0) + r1 sum match superroc_fp4_k_moe_gate_up_swiglu, so every value is bit-identical. hs layout: [rows * n_used][n_ff], then [rows][n_ff_s].
__global__ void superroc_fp4_k_moe_gate_up_all(int qtype, const uint8_t * gate, const uint8_t * up, size_t rb_k,
                                           const unsigned long long * recs,
                                           const uint8_t * gate_s, const uint8_t * up_s,
                                           const int8_t * xq, const float * xd, float * hs, float limit,
                                           int rows, int n_used, int n_ff, int n_ff_s, int k) {
    const int nr = rows * n_used * n_ff;
    const int b = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int nw = (int) blockDim.x >> 5;
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k / 32;
    __shared__ float red[32];
    const uint8_t * grow;
    const uint8_t * urow;
    int cnt;
    unsigned long long rec = 0;
    int j;
    int part = 0;
    if (b < nr) {
        const int gi = b / n_ff;
        if (gi >= (int) recs[0]) {
            return;
        }
        j = b - gi * n_ff;
        rec = recs[gi + 1];
        const size_t base = ((size_t) (rec & 0xffffULL) * (size_t) n_ff + (size_t) j) * rb_k;
        grow = gate + base;
        urow = up + base;
        cnt = (int) ((rec >> 16) & 0xffULL);
    } else {
        // the shared expert runs in parts of 4 rows, so the per-thread accumulators stay 4 wide
        const int sb = b - nr;
        part = sb / n_ff_s;
        j = sb - part * n_ff_s;
        const size_t base = (size_t) j * rb_k;
        grow = gate_s + base;
        urow = up_s + base;
        cnt = min(rows - part * 4, 4);
    }
    float sg[4] = {0.f, 0.f, 0.f, 0.f};
    float su[4] = {0.f, 0.f, 0.f, 0.f};
    for (int qb = tid; qb < nblk; qb += (int) blockDim.x) {
        const ls1_blk32 cg = ls1_load_blk32(qtype, grow + (size_t) qb * (size_t) tsz);
        const ls1_blk32 cu = ls1_load_blk32(qtype, urow + (size_t) qb * (size_t) tsz);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < cnt) {
                const int t = b < nr ? (int) ((rec >> (24 + 8 * m)) & 0xffULL) / n_used : part * 4 + m;
                const int8_t * xqt = xq + (size_t) t * (size_t) k + (size_t) qb * 32;
                const float xdt = xd[(size_t) t * (size_t) nblk + (size_t) qb];
                sg[m] += ls1_dot_blk32(cg, xqt, xdt);
                su[m] += ls1_dot_blk32(cu, xqt, xdt);
            }
        }
    }
    const int warp = tid >> 5;
    const bool lane0 = (tid & 31) == 0;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < cnt) {
            const float wg = ls1_warp_sum(sg[m]);
            const float wu = ls1_warp_sum(su[m]);
            if (lane0) {
                red[m * 2 * nw + warp] = wg;
                red[(m * 2 + 1) * nw + warp] = wu;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        for (int m = 0; m < cnt; ++m) {
            float g = 0.f;
            float u = 0.f;
            for (int w = 0; w < nw; ++w) {
                g += red[m * 2 * nw + w];
            }
            for (int w = 0; w < nw; ++w) {
                u += red[(m * 2 + 1) * nw + w];
            }
            const size_t out = b < nr
                ? (size_t) ((rec >> (24 + 8 * m)) & 0xffULL) * (size_t) n_ff + (size_t) j
                : (size_t) nr + (size_t) (part * 4 + m) * (size_t) n_ff_s + (size_t) j;
            hs[out] = superroc_fp4_swiglu_elem(g, u, limit);
        }
    }
}

// down for every routed slot and the shared expert, the weighted sum in slot order and the combine, one warp per output row of all verify rows. Each weight row
// is read once. out[t * k + j] is bit-identical to moe_y + shexp_y of the per-row path. MaxRows 32 serves
// several requests' rows in one launch: the same arithmetic, its partials packed for the 8 warps of a block.
template <int MaxRows>
__global__ void superroc_fp4_k_moe_down_all(int qtype, const uint8_t * down, size_t rb_ff,
                                        const unsigned long long * recs, const float * weights,
                                        const uint8_t * down_s, size_t rb_ff_s, const float * sig,
                                        const int8_t * hq, const float * hd, float * out,
                                        int rows, int n_used, int k, int n_ff, int n_ff_s) {
    const int lane = threadIdx.x & 31;
    const int sub = (int) (threadIdx.x >> 5);
    const int nwarps = (int) blockDim.x >> 5;
    const int j = (int) blockIdx.x * nwarps + sub;
    if (j >= k) {
        return;
    }
    constexpr int kWarpStride = MaxRows <= 8 ? 32 : 8;
    __shared__ float s_parts[MaxRows * 8 * kWarpStride];
    const int tsz = superroc_fp4_type_size(qtype);
    const int nb = n_ff / 32;
    const int nb_s = n_ff_s / 32;
    const int n_slots = rows * n_used;
    const int ngroups = (int) recs[0];
    for (int g = 0; g < ngroups; ++g) {
        const unsigned long long rec = recs[g + 1];
        const int cnt = (int) ((rec >> 16) & 0xffULL);
        const uint8_t * drow = down + ((size_t) (rec & 0xffffULL) * (size_t) k + (size_t) j) * rb_ff;
        float p[4] = {0.f, 0.f, 0.f, 0.f};
        for (int qb = lane; qb < nb; qb += 32) {
            const ls1_blk32 c = ls1_load_blk32(qtype, drow + (size_t) qb * (size_t) tsz);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < cnt) {
                    const size_t f = (size_t) ((rec >> (24 + 8 * m)) & 0xffULL);
                    p[m] += ls1_dot_blk32(c, hq + f * (size_t) n_ff + (size_t) qb * 32,
                                          hd[f * (size_t) nb + (size_t) qb]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < cnt) {
                const float w = ls1_warp_sum(p[m]);
                if (lane == 0) {
                    s_parts[((int) ((rec >> (24 + 8 * m)) & 0xffULL)) * kWarpStride + sub] = w;
                }
            }
        }
    }
    const size_t nr = (size_t) n_slots * (size_t) n_ff;
    const size_t nbr = (size_t) n_slots * (size_t) nb;
    const uint8_t * srow = down_s + (size_t) j * rb_ff_s;
    // the shared accumulator is one array over all rows: a part loop that
    // folded each part into out fused the re-add into an fma and rounded differently, so the
    // combine below stays the per-row one, verbatim.
    float ps[MaxRows] = {};
    for (int qb = lane; qb < nb_s; qb += 32) {
        const ls1_blk32 c = ls1_load_blk32(qtype, srow + (size_t) qb * (size_t) tsz);
#pragma unroll
        for (int t = 0; t < MaxRows; ++t) {
            if (t < rows) {
                ps[t] += ls1_dot_blk32(c, hq + nr + (size_t) t * (size_t) n_ff_s + (size_t) qb * 32,
                                       hd[nbr + (size_t) t * (size_t) nb_s + (size_t) qb]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < MaxRows; ++t) {
        if (t < rows) {
            ps[t] = ls1_warp_sum(ps[t]);
        }
    }
    if (lane == 0) {
        for (int t = 0; t < rows; ++t) {
            float acc = 0.f;
            for (int s = 0; s < n_used; ++s) {
                const int f = t * n_used + s;
                acc += weights[f] * s_parts[f * kWarpStride + sub];
            }
            float acc_s = 0.f;
            acc_s += sig[t] * ps[t];
            out[(size_t) t * (size_t) k + (size_t) j] = acc + acc_s;
        }
    }
}

// The hs scratch and its status word live in the slot sets above (one per
// stream). The router's own status word stays a single registered pointer: it
// is owned by superroc_fp4_route, which cannot free it, so that ONE read covers
// the whole decode token. See superroc_fp4_moe_dev_check.
static int * ls1_route_rc_d = nullptr;

// Device-routed grouped expert FFN for ONE token. `ids` and `weights` are DEVICE pointers
// (what superroc_fp4_route wrote); nothing is read back to the host and NOTHING SYNCS. The status
// word is left on the device for superroc_fp4_moe_dev_check() to read once per token -- reading it
// here would put back exactly the per-layer drain this path exists to remove.
// ROCmFP4 (100/101), plus Q8_0 (8) for the merged-gate_up SITU entries, and a
// single token; anything else returns SUPERROC_FP4_ERR_ARG so the caller
// can fall back to superroc_fp4_expert_ffn.
// Activation shared by the swiglu and merged-gate_up-SITU single-token impls below.
// kSitu reads gate and up from ONE merged pointer: gate row j of expert id is
// matrix row id*expert_rows + j, up row j is id*expert_rows + n_ff + j.
// kGelu (gemma4) reads gate row id*expert_rows + j from `gate` and up row
// id*expert_rows + j from `up`: a merged tensor passes up = gate_up advanced
// by n_ff rows and expert_rows = 2*n_ff, separate tensors expert_rows = n_ff.
enum class MoeAct : int { kSwiglu = 0, kSitu = 1, kGelu = 2 };

// GELU-tanh element (gemma4): 0.5*g*(1 + tanh(c*g*(1 + a*g*g))) * u, in f32,
// in the order of the model's CPU reference.
__device__ __forceinline__ float superroc_fp4_gelu_tanh_elem(float g, float u) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const float c = 0.79788456080286535587989211986876f;
    const float a = 0.044715f;
    const float t = tanhf(c * g * (1.0f + a * g * g));
    return 0.5f * g * (1.0f + t) * u;
}

// Gate/up + GELU for ONE token (gemma4 expert and dense feed-forward): one
// warp per (slot s, row j), lane l dots the 32-value blocks l, l+32, ... with
// ls1_dot_fp4_blk32_q8 (types 100, 101 and Q8_0) in ascending order, then
// ls1_warp_sum: one fixed order per shape. No CTA barrier, so a warp past
// the last row returns on its own. A bad id dots row 0 and reports through
// *rc. Index proof: gate/up rows id*expert_rows + j < n_expert*expert_rows of
// their tensors (j < n_ff <= expert_rows), blocks qb < k/32 of rb_k bytes;
// hs[s*n_ff + j] for s < n_used, j < n_ff.
__global__ void superroc_fp4_k_moe_gate_up_gelu_rows(int qtype, const uint8_t * gate,
                                    const uint8_t * up, size_t rb_k, const int * ids,
                                    const int8_t * xq, const float * xd, float * hs,
                                    int n_ff, int expert_rows, int n_used, int n_expert,
                                    int k, int * rc) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int lane = (int) threadIdx.x & 31;
    const int nwarps = (int) blockDim.x >> 5;
    const int r = (int) blockIdx.x * nwarps + (int) (threadIdx.x >> 5);
    if (r >= n_used * n_ff) {
        return;
    }
    const int s = r / n_ff;
    const int j = r - s * n_ff;
    const int id = ids[s];
    const bool ok = (id >= 0 && id < n_expert);
    if (!ok && lane == 0) {
        *rc = SUPERROC_FP4_ERR_ARG;
    }
    const size_t row = ok ? ((size_t) id * (size_t) expert_rows + (size_t) j) : 0;
    const uint8_t * gw = gate + row * rb_k;
    const uint8_t * uw = up + row * rb_k;
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k >> 5;
    float g = 0.f;
    float u = 0.f;
    for (int qb = lane; qb < nblk; qb += 32) {
        const size_t off = (size_t) qb * (size_t) tsz;
        g += ls1_dot_fp4_blk32_q8(qtype, gw + off, xq + (size_t) qb * 32, xd[qb]);
        u += ls1_dot_fp4_blk32_q8(qtype, uw + off, xq + (size_t) qb * 32, xd[qb]);
    }
    g = ls1_warp_sum(g);
    u = ls1_warp_sum(u);
    if (lane == 0) {
        hs[(size_t) s * (size_t) n_ff + (size_t) j] = superroc_fp4_gelu_tanh_elem(g, u);
    }
}

// Interleaved gate and up. Each thread still adds qb = threadIdx, threadIdx+64, ...
// and both dots still go through ls1_block_sum, so the floats match
// superroc_fp4_k_moe_gate_up_situ. The two rows are loaded in one K walk.
__global__ void superroc_fp4_k_moe_gate_up_situ_ilp(int qtype, const uint8_t * gate_up, size_t rb_k,
                                    const int * ids,
                                    const int8_t * xq, const float * xd,
                                    float * hs, float beta, float lb,
                                    int n_ff, int expert_rows, int n_expert, int k, int * rc) {
    const int r = (int) blockIdx.x;
    const int s = r / n_ff;
    const int j = r - s * n_ff;
    __shared__ float red[32];
    const int id = ids[s];
    const bool ok = (id >= 0 && id < n_expert);
    if (!ok && threadIdx.x == 0) {
        *rc = SUPERROC_FP4_ERR_ARG;
    }
    const size_t gbase = ok ? (((size_t) id * (size_t) expert_rows + (size_t) j) * rb_k) : 0;
    const size_t ubase = ok ? (((size_t) id * (size_t) expert_rows + (size_t) n_ff + (size_t) j) * rb_k) : 0;
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k / 32;
    float sg = 0.f;
    float su = 0.f;
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        sg += ls1_dot_fp4_blk32_q8(qtype, gate_up + gbase + (size_t) qb * (size_t) tsz,
                                  xq + (size_t) qb * 32, xd[qb]);
        su += ls1_dot_fp4_blk32_q8(qtype, gate_up + ubase + (size_t) qb * (size_t) tsz,
                                  xq + (size_t) qb * 32, xd[qb]);
    }
    const float g = ls1_block_sum(sg, red);
    const float u = ls1_block_sum(su, red);
    if (threadIdx.x == 0) {
        hs[(size_t) s * (size_t) n_ff + (size_t) j] = superroc_fp4_situ_elem(g, u, beta, lb);
    }
}

// SUPERROC_INK_EXPERT_SPLIT=1 records one hipEvent between the four single-token
// expert kernels, and only while armed (the profiled decode step). The pool is
// created on the first expert call of the process so the profiled step does not
// pay for hipEventCreate. 48 slots * 5 marks = 240; 512 leaves headroom.
static int moe_split_wanted() {
    static int v = -1;
    if (v < 0) {
        const char * e = ::superroc::core::GetEnv("SUPERROC_INK_EXPERT_SPLIT");
        v = (e != nullptr && e[0] == '1') ? 1 : 0;
    }
    return v;
}
struct MoeSplitAcc {
    hipEvent_t pool[512] = {};
    int used = 0;
    int arm = 0;
    int inited = 0;
    int trunc = 0;
};
static MoeSplitAcc g_moe_split;
static void moe_split_ensure() {
    if (!moe_split_wanted() || g_moe_split.inited) return;
    for (int i = 0; i < 512; ++i) {
        if (hipEventCreate(&g_moe_split.pool[i]) != hipSuccess) {
            g_moe_split.pool[i] = nullptr;
            break;
        }
    }
    g_moe_split.inited = 1;
}
static void moe_split_mark(hipStream_t stream) {
    moe_split_ensure();
    if (!g_moe_split.arm || !g_moe_split.inited) return;
    if (g_moe_split.used >= 512 || g_moe_split.pool[g_moe_split.used] == nullptr) {
        g_moe_split.trunc = 1;
        return;
    }
    if (hipEventRecord(g_moe_split.pool[g_moe_split.used], stream) != hipSuccess) {
        g_moe_split.trunc = 1;
        return;
    }
    g_moe_split.used += 1;
}
static int ls1_launch_situ_gate(int qtype, const uint8_t * gate_up, size_t rb_k, const int * ids,
                                const int8_t * xq, const float * xd, float * hs, float beta, float lb,
                                int n_ff, int expert_rows, int n_used, int n_expert, int k, int * rc,
                                int8_t * fold_qs, float * fold_ds, int * folded, hipStream_t stream);

// The down launch that ends a mixture layer (defined below its kernel).
static bool ls1_layer_end_ok(int qtype, int rows, int k, int n_ff, const superroc_fp4_layer_end * end);
static int ls1_launch_down_rows_side_norm(
        int qtype, const void * down, size_t rb_ff, const int * ids_d, const float * weights_d,
        const int8_t * hq, const float * hd, float * y, int rows, int n_used, int n_expert,
        int k, int n_ff, int * rc, const superroc_fp4_layer_end & end, hipStream_t stream);

// Debug check (defined below the wave kernel it compares against).
static void ls1_qfold_moe_verify(int qtype, const uint8_t * gate_up, size_t rb_k,
                                 const int * ids, const int8_t * xq, const float * xd,
                                 float * hs, float beta, float lb,
                                 int n_ff, int expert_rows, int n_used, int n_expert, int k,
                                 int * rc, int8_t * fold_qs, float * fold_ds, size_t nn,
                                 hipStream_t stream);

// QFOLD_MOE rows folds (defined below the wave helpers they reuse).
__global__ void superroc_fp4_k_moe_gate_up_situ_batch_fold(int qtype, const uint8_t * gate_up, size_t rb_k,
                                    const int * ids,
                                    const int8_t * xq, const float * xd,
                                    float * hs, float beta, float lb,
                                    int n_ff, int expert_rows, int n_used, int n_expert, int k, int * rc,
                                    int8_t * fold_hq, float * fold_hd);
__global__ void superroc_fp4_k_moe_gate_up_situ_union_fold(int qtype, const uint8_t * gate_up, size_t rb_k,
                                    const int * ids,
                                    const int8_t * xq, const float * xd,
                                    float * hs, float beta, float lb,
                                    int n_ff, int expert_rows, int n_used, int n_expert, int k, int npairs, int * rc,
                                    int8_t * fold_hq, float * fold_hd);

// quantize_x == false reuses the FFN_X slot's Q8 copy of x (see the _xq entry point).
static int expert_ffn_dev_impl2(
        int qtype, const void * gate, const void * up, const void * down,
        const float * x, const int * ids_d, const float * weights_d,
        int n_used, int n_expert, int k, int n_ff, float limit, float * y,
        hipStream_t stream, bool quantize_x,
        MoeAct act, int expert_rows, float beta, float lb,
        const superroc_fp4_q8_0_side * side = nullptr,
        int * side_done = nullptr, bool fold_swiglu_hq = false) {
    if (side_done != nullptr) *side_done = 0;
    const size_t rb_k = superroc_fp4_row_bytes(qtype, k);
    const size_t rb_ff = superroc_fp4_row_bytes(qtype, n_ff);
    if (!gate || !up || !down || !x || !ids_d || !weights_d || !y) return SUPERROC_FP4_ERR_ARG;
    if (qtype != SUPERROC_FP4_Q4_0_ROCMFP4 && qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST &&
        qtype != SUPERROC_FP4_Q8_0) return SUPERROC_FP4_ERR_ARG;
    if (act == MoeAct::kSwiglu && qtype == SUPERROC_FP4_Q8_0) return SUPERROC_FP4_ERR_ARG;
    if (rb_k == 0 || rb_ff == 0 || n_used <= 0 || n_expert <= 0 || k <= 0 || n_ff <= 0) {
        return SUPERROC_FP4_ERR_ARG;
    }
    if ((k % 32) != 0 || (n_ff % 32) != 0) return SUPERROC_FP4_ERR_ARG;
    if (act == MoeAct::kSitu) {
        if (expert_rows != 2 * n_ff) return SUPERROC_FP4_ERR_ARG;
    }
    if (act == MoeAct::kGelu) {
        if (expert_rows != n_ff && expert_rows != 2 * n_ff) return SUPERROC_FP4_ERR_ARG;
    }

    const int set = superroc_fp4_slots_for_stream_at(stream, __func__, (long) k, false);
    if (set < 0) return set;  // Refused: the caller declines, never waits.
    const size_t nn = (size_t) n_used * (size_t) n_ff;
    float * moe_hs = nullptr;
    int * moe_rc = nullptr;
    int rc = superroc_fp4_slots_grow_hs(set, nn, stream, &moe_hs, &moe_rc);
    if (rc != SUPERROC_FP4_OK) return rc;

    // Marks stay on when x was quantised by its producer, so the quant_x
    // span is the empty gap and the other three spans still line up.
    const bool split = act == MoeAct::kSitu && g_moe_split.arm != 0;
    if (split) moe_split_mark(stream);
    if (quantize_x) {
        rc = superroc_fp4_quant_q8(x, k, SUPERROC_FP4_LS1_SLOT_FFN_X, stream);
        if (rc != SUPERROC_FP4_OK) return rc;
    }
    if (split) moe_split_mark(stream);
    int8_t * xq = nullptr;
    float * xd = nullptr;
    if (superroc_fp4_slots_get_q8(set, SUPERROC_FP4_LS1_SLOT_FFN_X, k, &xq, &xd) != SUPERROC_FP4_OK) {
        return SUPERROC_FP4_ERR_HIP;
    }

    // One CTA per (slot, row): the kernel takes its slot from blockIdx / n_ff, so the
    // grid is exactly n_ff * n_used (n_ff need not be a multiple of 64).
    // With SUPERROC_INK_QFOLD_MOE=1 the wave gate folds the MOE_H q8_1
    // quant in and `folded` says so; the standalone quant below is then skipped.
    const bool fold_moe = act == MoeAct::kSitu && ls1_qfold_moe();
    int8_t * fold_qs = nullptr;
    float * fold_ds = nullptr;
    if (fold_moe) {
        // Grow-or-get (the quant entry's accessor): on the first call the slot
        // does not exist yet, so the non-growing getter would refuse.
        if (superroc_fp4_slots_grow_q8(set, SUPERROC_FP4_LS1_SLOT_MOE_H, (int) nn, stream,
                                       &fold_qs, &fold_ds) != SUPERROC_FP4_OK) {
            return SUPERROC_FP4_ERR_HIP;
        }
    }
    int folded = 0;
    if (act == MoeAct::kSitu) {
        rc = ls1_launch_situ_gate(qtype, (const uint8_t *) gate, rb_k, ids_d, xq, xd, moe_hs,
                                  beta, lb, n_ff, expert_rows, n_used, n_expert, k, moe_rc,
                                  fold_qs, fold_ds, &folded, stream);
        if (rc != SUPERROC_FP4_OK) return rc;
    } else if (act == MoeAct::kGelu) {
        const int gnw = 8;
        superroc_fp4_k_moe_gate_up_gelu_rows<<<(unsigned) ls1_gemv_blocks((int) nn, gnw),
                                               (unsigned) gnw * 32, 0, stream>>>(
            qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k, ids_d, xq, xd,
            moe_hs, n_ff, expert_rows, n_used, n_expert, k, moe_rc);
        if ((rc = ls1_chk("moe gate/up gelu")) != SUPERROC_FP4_OK) return rc;
    } else if (fold_swiglu_hq && (nn % 32) == 0 &&
               nn / 32 <= (size_t) kLs1FoldGroups) {
        // The gate/up launch also writes the MOE_H Q8_1 copy of hs.
        if (superroc_fp4_slots_grow_q8(set, SUPERROC_FP4_LS1_SLOT_MOE_H,
                                       (int) nn, stream, &fold_qs,
                                       &fold_ds) != SUPERROC_FP4_OK) {
            return SUPERROC_FP4_ERR_HIP;
        }
        superroc_fp4_k_moe_gate_up_swiglu_fold<<<
            (unsigned) n_ff * (unsigned) n_used, 64, 0, stream>>>(
            qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k, ids_d,
            xq, xd, moe_hs, limit, n_ff, n_expert, k, moe_rc, fold_qs,
            fold_ds);
        if ((rc = ls1_chk("moe gate/up fold")) != SUPERROC_FP4_OK) return rc;
        folded = 1;
    } else {
        superroc_fp4_k_moe_gate_up_swiglu<<<(unsigned) n_ff * (unsigned) n_used, 64, 0, stream>>>(
            qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k,
            ids_d, xq, xd, moe_hs, limit, n_ff, n_expert, k, moe_rc);
        if ((rc = ls1_chk("moe gate/up")) != SUPERROC_FP4_OK) return rc;
    }
    if (split) moe_split_mark(stream);

    if (folded != 0 && act == MoeAct::kSitu && ls1_qfold_moe_check()) {
        ls1_qfold_moe_verify(qtype, (const uint8_t *) gate, rb_k, ids_d, xq, xd, moe_hs,
                             beta, lb, n_ff, expert_rows, n_used, n_expert, k, moe_rc,
                             fold_qs, fold_ds, nn, stream);
    }
    if (folded == 0) {
        rc = superroc_fp4_quant_q8(moe_hs, (int) nn, SUPERROC_FP4_LS1_SLOT_MOE_H, stream);
        if (rc != SUPERROC_FP4_OK) return rc;
    }
    if (split) moe_split_mark(stream);
    int8_t * hq = nullptr;
    float * hd = nullptr;
    if (superroc_fp4_slots_get_q8(set, SUPERROC_FP4_LS1_SLOT_MOE_H, (int) nn, &hq, &hd) != SUPERROC_FP4_OK) {
        return SUPERROC_FP4_ERR_HIP;
    }

    // The down half defaults ON. It is MEASURED bit-identical
    // (max_rel_diff 0, 0 differing of 2560, all three configurations), so it carries no
    // numerical risk, and it is 1.22x faster on the isolated A/B.
    // (An earlier revision of this file had lost the branch here entirely, which is why
    // the first phase-7 "variant ON" numbers turned out to have exercised ONLY the
    // plain-GEMV half.)
    if (ls1_variant_down()) {
        const int nwarps = 8;
        if (n_ff == 512 && (k % 2) == 0 && ls1_down_pairs16()) {
            if (side != nullptr && side_done != nullptr && side->hidden != nullptr && side->m == k) {
                const superroc_fp4_layer_end end{side->a, side->x, side->y, side->k,
                                                 side->hidden, side->norm_weight, side->normed, side->eps};
                if (ls1_layer_end_ok(qtype, 1, k, n_ff, &end)) {
                    rc = ls1_launch_down_rows_side_norm(qtype, down, rb_ff, ids_d, weights_d, hq, hd, y, 1,
                                                        n_used, n_expert, k, n_ff, moe_rc, end, stream);
                    if (rc == SUPERROC_FP4_OK) *side_done = 2;
                    return rc;
                }
            }
            if (side != nullptr && side_done != nullptr) {
                // The side matvec takes the blocks after the down grid.
                const int down_blocks = ls1_gemv_blocks(k / 2, nwarps);
                const int side_blocks = ls1_gemv_blocks(side->m / 2, nwarps);
                fp4_k_moe_down_weighted_pairs16_side<<<
                    down_blocks + side_blocks, nwarps * 32, 0, stream>>>(
                    qtype, (const uint8_t *) down, rb_ff, ids_d, weights_d,
                    hq, hd, y, n_used, n_expert, k, n_ff,
                    1 << 20, moe_rc, down_blocks, side->a, side->x, side->y,
                    (size_t) side->m, (size_t) side->k);
                rc = ls1_chk("moe down pairs16 side");
                if (rc == SUPERROC_FP4_OK) *side_done = 1;
                return rc;
            }
            fp4_k_moe_down_weighted_pairs16<<<ls1_gemv_blocks(k / 2, nwarps), nwarps * 32, 0, stream>>>(
                qtype, (const uint8_t *) down, rb_ff, ids_d, weights_d,
                hq, hd, y, n_used, n_expert, k, n_ff,
                1 << 20, moe_rc);
            return ls1_chk("moe down pairs16");
        }
        // Modes 1 and 2 use the overlapped down. Mode 0 and mode 3 keep the
        // weighted-rows down (mode 0's kernel). Unset is mode 3 only for
        // type 100, so type 101 takes this weighted-rows kernel as mode 0.
        const int wave = ls1_moe_wave_for(qtype);
        if (act == MoeAct::kSitu && (wave == 1 || wave == 2)) {
            superroc_fp4_k_moe_down_rows_mlp<<<ls1_gemv_blocks(k, nwarps), nwarps * 32, 0, stream>>>(
                qtype, (const uint8_t *) down, rb_ff, ids_d, weights_d,
                hq, hd, y, n_used, n_expert, k, n_ff,
                1 << 20, moe_rc);
        } else if (act == MoeAct::kSitu &&
                   (qtype == SUPERROC_FP4_Q4_0_ROCMFP4 || qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST) &&
                   (ls1_situ_down_rows_per_wave() == 2 || ls1_situ_down_rows_per_wave() == 4)) {
            // R rows of k per wave (types 100/101 only), nwarps from env.
            // R=1 keeps the kernel below; the R variant is bit-identical.
            const int dr = ls1_situ_down_rows_per_wave();
            const int dnw = ls1_situ_down_nwarps();
            const int nwaves = (k + dr - 1) / dr;
            if (dr == 2) {
                superroc_fp4_k_moe_down_weighted_rows_r<2><<<(unsigned) ls1_gemv_blocks(nwaves, dnw), (unsigned) dnw * 32, 0, stream>>>(
                    qtype, (const uint8_t *) down, rb_ff, ids_d, weights_d,
                    hq, hd, y, n_used, n_expert, k, n_ff, moe_rc);
            } else {
                superroc_fp4_k_moe_down_weighted_rows_r<4><<<(unsigned) ls1_gemv_blocks(nwaves, dnw), (unsigned) dnw * 32, 0, stream>>>(
                    qtype, (const uint8_t *) down, rb_ff, ids_d, weights_d,
                    hq, hd, y, n_used, n_expert, k, n_ff, moe_rc);
            }
            if (split) moe_split_mark(stream);
            return ls1_chk("moe down rows r");
        } else {
            // R=1 keeps today's kernel; the width still follows the env
            // (default 8 = today) on the situ 100/101 path.
            int dnw0 = nwarps;
            if (act == MoeAct::kSitu &&
                (qtype == SUPERROC_FP4_Q4_0_ROCMFP4 || qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST)) {
                dnw0 = ls1_situ_down_nwarps();
            }
            superroc_fp4_k_moe_down_weighted_rows<<<(unsigned) ls1_gemv_blocks(k, dnw0), (unsigned) dnw0 * 32, 0, stream>>>(
                qtype, (const uint8_t *) down, rb_ff, ids_d, weights_d,
                hq, hd, y, n_used, n_expert, k, n_ff,
                1 << 20, moe_rc);
        }
        if (split) moe_split_mark(stream);
        return ls1_chk("moe down rows");
    }
    superroc_fp4_k_moe_down_weighted<<<(unsigned) k, 64, 0, stream>>>(qtype, (const uint8_t *) down, rb_ff,
                                              ids_d, weights_d,
                                              hq, hd,
                                              y, n_used, n_expert, k, n_ff, moe_rc);
    if (split) moe_split_mark(stream);
    return ls1_chk("moe down");
}

// The pre-SITU single-token impl: identical to before, via the shared body.
static int expert_ffn_dev_impl(
        int qtype, const void * gate, const void * up, const void * down,
        const float * x, const int * ids_d, const float * weights_d,
        int n_used, int n_expert, int k, int n_ff, float limit, float * y,
        hipStream_t stream, bool quantize_x) {
    return expert_ffn_dev_impl2(qtype, gate, up, down, x, ids_d, weights_d, n_used, n_expert,
                                k, n_ff, limit, y, stream, quantize_x,
                                MoeAct::kSwiglu, 0, 0.0f, 0.0f);
}

extern "C" int superroc_fp4_expert_ffn_dev(
        int qtype, const void * gate, const void * up, const void * down,
        const float * x, const int * ids_d, const float * weights_d,
        int n_used, int n_expert, int k, int n_ff, float limit, float * y,
        hipStream_t stream) {
    return expert_ffn_dev_impl(qtype, gate, up, down, x, ids_d, weights_d, n_used, n_expert,
                               k, n_ff, limit, y, stream, true);
}

extern "C" int superroc_fp4_expert_ffn_dev_xq(
        int qtype, const void * gate, const void * up, const void * down,
        const float * x, const int * ids_d, const float * weights_d,
        int n_used, int n_expert, int k, int n_ff, float limit, float * y,
        hipStream_t stream) {
    return expert_ffn_dev_impl(qtype, gate, up, down, x, ids_d, weights_d, n_used, n_expert,
                               k, n_ff, limit, y, stream, false);
}

// superroc_fp4_expert_ffn_dev_xq with a Q8_0 side matvec in the down launch.
// The side runs only on the pairs16 down path; anywhere else *side_done stays
// 0, nothing of the side is queued and the caller launches it itself.
// fold_hq != 0 folds the MOE_H quant into the gate/up launch.
extern "C" int superroc_fp4_expert_ffn_dev_xq_side(
        int qtype, const void * gate, const void * up, const void * down,
        const float * x, const int * ids_d, const float * weights_d,
        int n_used, int n_expert, int k, int n_ff, float limit, float * y,
        const struct superroc_fp4_q8_0_side * side, int * side_done,
        int fold_hq, hipStream_t stream) {
    if (side_done == nullptr) return SUPERROC_FP4_ERR_ARG;
    *side_done = 0;
    const bool side_ok =
        side != nullptr && side->a != nullptr && side->x != nullptr &&
        side->y != nullptr && side->m >= 2 && (side->m % 2) == 0 &&
        side->k > 0 && (side->k % 32) == 0;
    return expert_ffn_dev_impl2(qtype, gate, up, down, x, ids_d, weights_d,
                                n_used, n_expert, k, n_ff, limit, y, stream,
                                false,
                                MoeAct::kSwiglu, 0, 0.0f, 0.0f,
                                side_ok ? side : nullptr, side_done,
                                fold_hq != 0);
}

// Merged gate_up + SITU expert FFN for ONE token. `gate_up` holds 2*n_ff rows per
// expert (gate rows 0..n_ff-1, up rows n_ff..2*n_ff-1 of each expert). Same slots,
// quantisation and down path as the swiglu entry; nothing accumulates into y.
extern "C" int superroc_fp4_expert_ffn_dev_situ(
        int qtype, const void * gate_up, const void * down,
        const float * x, const int * ids_d, const float * weights_d,
        int n_used, int n_expert, int k, int n_ff, float beta, float lb, float * y,
        hipStream_t stream) {
    if (!gate_up) return SUPERROC_FP4_ERR_ARG;
    return expert_ffn_dev_impl2(qtype, gate_up, gate_up, down, x, ids_d, weights_d, n_used, n_expert,
                                k, n_ff, 0.0f, y, stream, true,
                                MoeAct::kSitu, 2 * n_ff, beta, lb);
}

// situ that reuses the FFN_X slot. The caller has already written Q8_1 there
// with the same arithmetic as superroc_fp4_quant_q8, on this stream.
extern "C" int superroc_fp4_expert_ffn_dev_situ_xq(
        int qtype, const void * gate_up, const void * down,
        const float * x, const int * ids_d, const float * weights_d,
        int n_used, int n_expert, int k, int n_ff, float beta, float lb, float * y,
        hipStream_t stream) {
    if (!gate_up) return SUPERROC_FP4_ERR_ARG;
    return expert_ffn_dev_impl2(qtype, gate_up, gate_up, down, x, ids_d, weights_d, n_used, n_expert,
                                k, n_ff, 0.0f, y, stream, false,
                                MoeAct::kSitu, 2 * n_ff, beta, lb);
}

// gemma4 GELU expert FFN for ONE token, merged gate_up (2*n_ff rows per
// expert). Same slots, quantisation and down path as the situ entry; WRITES y.
extern "C" int superroc_fp4_expert_ffn_dev_gelu(
        int qtype, const void * gate_up, const void * down,
        const float * x, const int * ids_d, const float * weights_d,
        int n_used, int n_expert, int k, int n_ff, float * y,
        hipStream_t stream) {
    if (!gate_up) return SUPERROC_FP4_ERR_ARG;
    const size_t rb_k = superroc_fp4_row_bytes(qtype, k);
    if (rb_k == 0 || n_ff <= 0) return SUPERROC_FP4_ERR_ARG;
    const uint8_t * up = (const uint8_t *) gate_up + (size_t) n_ff * rb_k;
    return expert_ffn_dev_impl2(qtype, gate_up, up, down, x, ids_d, weights_d, n_used, n_expert,
                                k, n_ff, 0.0f, y, stream, true,
                                MoeAct::kGelu, 2 * n_ff, 0.0f, 0.0f);
}

// The same with separate gate and up tensors of n_ff rows per expert (the
// gemma4 dense feed-forward passes n_used = n_expert = 1, id 0, weight 1).
extern "C" int superroc_fp4_expert_ffn_dev_gelu_split(
        int qtype, const void * gate, const void * up, const void * down,
        const float * x, const int * ids_d, const float * weights_d,
        int n_used, int n_expert, int k, int n_ff, float * y,
        hipStream_t stream) {
    return expert_ffn_dev_impl2(qtype, gate, up, down, x, ids_d, weights_d, n_used, n_expert,
                                k, n_ff, 0.0f, y, stream, true,
                                MoeAct::kGelu, n_ff, 0.0f, 0.0f);
}

// moebatch: buffers for superroc_fp4_expert_ffn_dev_batch only, one group per slot set. Separate from the Q8 slots on purpose: a captured decode graph holds
// those slots' pointers, and growing one would free memory the graph still reads. Kept for the life of the process.
struct MoeBatchBuffers {
    int8_t * xq = nullptr; float * xd = nullptr; int x_cap = 0;
    int8_t * hq = nullptr; float * hd = nullptr; int h_cap = 0;
    float * hs = nullptr; size_t hs_cap = 0;
    unsigned long long * rec = nullptr;
    unsigned long long * rec_wide = nullptr;  // 257 records, then 32 floats the plan kernel fills
    float * part = nullptr; size_t part_cap = 0;  // the ordered down's one value per slot and output row
    int * uplan = nullptr; size_t uplan_cap = 0;
    float * upart = nullptr; size_t upart_cap = 0;
};
static std::mutex g_moe_batch_mu;
static std::map<int, MoeBatchBuffers> g_moe_batch;

static int moe_batch_grow_q8(int8_t ** q, float ** d, int * cap, int total, hipStream_t stream) {
    if (total <= *cap && *q != nullptr && *d != nullptr) return SUPERROC_FP4_OK;
    if (hipStreamSynchronize(stream) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
    if (*q != nullptr && hipFree(*q) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
    if (*d != nullptr && hipFree(*d) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
    *q = nullptr; *d = nullptr; *cap = 0;
    if (hipMalloc((void **) q, (size_t) total + SUPERROC_FP4_TAIL_PAD) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
    if (hipMalloc((void **) d, (size_t) (total / 32) * sizeof(float) + SUPERROC_FP4_TAIL_PAD) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
    *cap = total;
    return SUPERROC_FP4_OK;
}

// moebatch: every row of one MoE layer in one launch per stage. Bit-identical to
// Shared batch body behind superroc_fp4_expert_ffn_dev_batch (kSwiglu, separate gate/up)
// and superroc_fp4_expert_ffn_dev_batch_situ (kSitu, one merged pointer). min_rows keeps
// the swiglu contract (rows >= 2, the caller falls back to its per-row loop) while the
// situ test compares rows >= 1 against the per-row entry.
static int expert_ffn_dev_batch_impl2(
        int qtype, const void * gate, const void * up, const void * down,
        const float * x, const int * ids_d, const float * weights_d,
        int rows, int n_used, int n_expert, int k, int n_ff, float limit, float * y,
        hipStream_t stream, int quantize_x,
        MoeAct act, int expert_rows, float beta, float lb, int min_rows,
        const int8_t *xq_ext = nullptr, const float *xd_ext = nullptr) {
    const size_t rb_k = superroc_fp4_row_bytes(qtype, k);
    const size_t rb_ff = superroc_fp4_row_bytes(qtype, n_ff);
    const bool has_xq = (xq_ext != nullptr && xd_ext != nullptr);
    if (!gate || !up || !down || (!x && !has_xq) || !ids_d || !weights_d || !y) return SUPERROC_FP4_ERR_ARG;
    if (qtype != SUPERROC_FP4_Q4_0_ROCMFP4 && qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST &&
        qtype != SUPERROC_FP4_Q8_0) return SUPERROC_FP4_ERR_ARG;
    if (act == MoeAct::kSwiglu && qtype == SUPERROC_FP4_Q8_0) return SUPERROC_FP4_ERR_ARG;
    if (rb_k == 0 || rb_ff == 0 || rows < min_rows || n_used <= 0 || n_expert <= 0 || k <= 0 || n_ff <= 0) return SUPERROC_FP4_ERR_ARG;
    if ((k % 32) != 0 || (n_ff % 64) != 0 || !ls1_variant_down()) return SUPERROC_FP4_ERR_ARG;
    if (act == MoeAct::kSitu) {
        if (expert_rows != 2 * n_ff) return SUPERROC_FP4_ERR_ARG;
    }
    const int set = superroc_fp4_slots_for_stream_at(stream, __func__, (long) k, false);
    if (set < 0) return set;
    int * moe_rc = nullptr;
    {
        SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
        std::lock_guard<std::mutex> lk(mgr.mu);
        moe_rc = mgr.sets[(size_t) set].moe_rc;
    }
    if (moe_rc == nullptr) return SUPERROC_FP4_ERR_ARG;
    const size_t nn = (size_t) rows * (size_t) n_used * (size_t) n_ff;
    const int total_k = rows * k;
    int8_t * xq = nullptr; float * xd = nullptr; int8_t * hq = nullptr; float * hd = nullptr; float * hs = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_moe_batch_mu);
        MoeBatchBuffers & B = g_moe_batch[set];
        if (xq_ext != nullptr && xd_ext != nullptr) {
            // rows fold: no B.xq growth; the caller holds the quant.
        } else if (quantize_x) {
            int rc = moe_batch_grow_q8(&B.xq, &B.xd, &B.x_cap, total_k, stream);
            if (rc != SUPERROC_FP4_OK) return rc;
        } else if (B.xq == nullptr || B.x_cap < total_k) {
            return SUPERROC_FP4_ERR_ARG;
        }
        int rc = moe_batch_grow_q8(&B.hq, &B.hd, &B.h_cap, (int) nn, stream);
        if (rc != SUPERROC_FP4_OK) return rc;
        if (nn > B.hs_cap || B.hs == nullptr) {
            if (hipStreamSynchronize(stream) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
            if (B.hs != nullptr && hipFree(B.hs) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
            B.hs = nullptr; B.hs_cap = 0;
            if (hipMalloc((void **) &B.hs, nn * sizeof(float)) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
            B.hs_cap = nn;
        }
        if (xq_ext != nullptr && xd_ext != nullptr) {
            // rows fold: the caller holds the rows input Q8_1 already.
            xq = const_cast<int8_t *>(xq_ext);
            xd = const_cast<float *>(xd_ext);
        } else {
            xq = B.xq; xd = B.xd;
        }
        hq = B.hq; hd = B.hd; hs = B.hs;
    }
    const int threads = 256;
    if (xq_ext != nullptr && xd_ext != nullptr) {
        // rows fold: no x-quant launch.
    } else if (quantize_x) {
        const int nb = total_k / 32;
        superroc_fp4_k_q8_1_quant<<<(nb + threads - 1) / threads, threads, 0, stream>>>(x, xq, xd, nb);
        const int qrc = ls1_chk("moe batch quant x");
        if (qrc != SUPERROC_FP4_OK) return qrc;
    }
    // QFOLD_MOE: with the switch on and 32-aligned geometry the fold gate
    // computes the situ hs with the R=1 wave body (bit-identical) and writes
    // the MOE_H Q8_1 itself, so the standalone h-quant below is skipped.
    const bool fp4 = (qtype == SUPERROC_FP4_Q4_0_ROCMFP4 || qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST);
    bool folded_h = false;
    int rc = SUPERROC_FP4_OK;
    if (act == MoeAct::kSitu) {
        if (fp4 && ls1_qfold_moe() && (nn % 32) == 0 && (n_ff % 32) == 0) {
            const int grid_f = (int) (nn / 32);
            superroc_fp4_k_moe_gate_up_situ_batch_fold<<<(unsigned) grid_f, 256, 0, stream>>>(
                qtype, (const uint8_t *) gate, rb_k, ids_d, xq, xd, hs, beta, lb,
                n_ff, expert_rows, n_used, n_expert, k, moe_rc, hq, hd);
            folded_h = true;
            rc = ls1_chk("moe gate/up batch fold");
            if (rc != SUPERROC_FP4_OK) return rc;
        } else {
            superroc_fp4_k_moe_gate_up_situ_batch<<<(unsigned) nn, 64, 0, stream>>>(
                qtype, (const uint8_t *) gate, rb_k,
                ids_d, xq, xd, hs, beta, lb, n_ff, expert_rows, n_used, n_expert, k, moe_rc);
            int rc2 = ls1_chk("moe gate/up batch");
            if (rc2 != SUPERROC_FP4_OK) return rc2;
        }
    } else {
        superroc_fp4_k_moe_gate_up_swiglu_batch<<<(unsigned) nn, 64, 0, stream>>>(
            qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k,
            ids_d, xq, xd, hs, limit, n_ff, n_used, n_expert, k, moe_rc);
        int rc2 = ls1_chk("moe gate/up batch");
        if (rc2 != SUPERROC_FP4_OK) return rc2;
    }
    if (!folded_h) {
        const int nbh = (int) (nn / 32);
        superroc_fp4_k_q8_1_quant<<<(nbh + threads - 1) / threads, threads, 0, stream>>>(hs, hq, hd, nbh);
        rc = ls1_chk("moe batch quant h");
        if (rc != SUPERROC_FP4_OK) return rc;
    }
    const int nwarps = 8;
    superroc_fp4_k_moe_down_weighted_rows_batch<<<ls1_gemv_blocks(total_k, nwarps), nwarps * 32, 0, stream>>>(
        qtype, (const uint8_t *) down, rb_ff, ids_d, weights_d,
        hq, hd, y, rows, n_used, n_expert, k, n_ff, moe_rc);
    return ls1_chk("moe down rows batch");
}

static int ls1_launch_down_rows_side_norm(
        int qtype, const void * down, size_t rb_ff, const int * ids_d, const float * weights_d,
        const int8_t * hq, const float * hd, float * y, int rows, int n_used, int n_expert,
        int k, int n_ff, int * rc, const superroc_fp4_layer_end & end, hipStream_t stream) {
    const int nwarps = 8;
    const int down_blocks = ls1_gemv_blocks(k / 2, nwarps);
    const superroc::hip::rows_epilogue::AddNorm norm{end.hidden, end.norm_weight, end.normed,
                                                     (uint32_t) k, end.eps};
    const auto launch = [&]<int kRows>() {
        superroc_fp4_k_moe_down_rows_side_norm<kRows>
            <<<(unsigned) ((kRows + 1) * down_blocks), nwarps * 32, 0, stream>>>(
                qtype, (const uint8_t *) down, rb_ff, ids_d, weights_d, hq, hd, y, n_used, n_expert,
                k, n_ff, rc, down_blocks, end.shared_down, end.shared_x, end.shared_y, end.shared_k,
                norm);
    };
    switch (rows) {
        case 1: launch.template operator()<1>(); break;
        case 2: launch.template operator()<2>(); break;
        case 3: launch.template operator()<3>(); break;
        default: launch.template operator()<4>(); break;
    }
    return ls1_chk("moe down rows side norm");
}

static bool ls1_layer_end_ok(int qtype, int rows, int k, int n_ff, const superroc_fp4_layer_end * end) {
    return end != nullptr && (qtype == SUPERROC_FP4_Q4_0_ROCMFP4 || qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST) &&
           rows >= 1 && rows <= 4 && n_ff == 512 && k > 0 && (k % 32) == 0 && end->shared_k > 0 &&
           (end->shared_k % 32) == 0 && end->shared_down && end->shared_x && end->shared_y &&
           end->hidden && end->normed && ls1_variant_down() && ls1_down_pairs16();
}

extern "C" int superroc_fp4_rows_x_map(int rows, int k, int8_t ** qs, float ** ds, hipStream_t stream) {
    if (rows <= 0 || k <= 0 || (k % 32) != 0 || qs == nullptr || ds == nullptr) return SUPERROC_FP4_ERR_ARG;
    const int set = superroc_fp4_slots_for_stream_at(stream, __func__, (long) k, false);
    if (set < 0) return set;
    std::lock_guard<std::mutex> lk(g_moe_batch_mu);
    MoeBatchBuffers & B = g_moe_batch[set];
    const int rc = moe_batch_grow_q8(&B.xq, &B.xd, &B.x_cap, rows * k, stream);
    if (rc != SUPERROC_FP4_OK) return rc;
    *qs = B.xq; *ds = B.xd;
    return SUPERROC_FP4_OK;
}

extern "C" int superroc_fp4_expert_ffn_rows_end(
        int qtype, const void * gate, const void * up, const void * down,
        const int * ids_d, const float * weights_d, int rows, int n_used, int n_expert, int k,
        int n_ff, float limit, float * y, const superroc_fp4_layer_end * end, hipStream_t stream) {
    if (!gate || !up || !down || !ids_d || !weights_d || !y || rows < 2 || n_used <= 0 || n_expert <= 0 ||
        !ls1_layer_end_ok(qtype, rows, k, n_ff, end)) {
        return SUPERROC_FP4_ERR_ARG;
    }
    const size_t nn = (size_t) rows * (size_t) n_used * (size_t) n_ff;
    if (nn / 32 > (size_t) kLs1FoldGroups) return SUPERROC_FP4_ERR_ARG;
    const int set = superroc_fp4_slots_for_stream_at(stream, __func__, (long) k, false);
    if (set < 0) return set;
    int * moe_rc = nullptr;
    {
        SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
        std::lock_guard<std::mutex> lk(mgr.mu);
        moe_rc = mgr.sets[(size_t) set].moe_rc;
    }
    if (moe_rc == nullptr) return SUPERROC_FP4_ERR_ARG;
    int8_t * xq = nullptr; float * xd = nullptr; int8_t * hq = nullptr; float * hd = nullptr; float * hs = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_moe_batch_mu);
        MoeBatchBuffers & B = g_moe_batch[set];
        if (B.xq == nullptr || B.x_cap < rows * k) return SUPERROC_FP4_ERR_ARG;
        const int rc = moe_batch_grow_q8(&B.hq, &B.hd, &B.h_cap, (int) nn, stream);
        if (rc != SUPERROC_FP4_OK) return rc;
        if (nn > B.hs_cap || B.hs == nullptr) {
            if (hipStreamSynchronize(stream) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
            if (B.hs != nullptr && hipFree(B.hs) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
            B.hs = nullptr; B.hs_cap = 0;
            if (hipMalloc((void **) &B.hs, nn * sizeof(float)) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
            B.hs_cap = nn;
        }
        xq = B.xq; xd = B.xd; hq = B.hq; hd = B.hd; hs = B.hs;
    }
    superroc_fp4_k_moe_gate_up_swiglu_batch_fold<<<(unsigned) nn, 64, 0, stream>>>(
        qtype, (const uint8_t *) gate, (const uint8_t *) up, superroc_fp4_row_bytes(qtype, k),
        ids_d, xq, xd, hs, limit, n_ff, n_used, n_expert, k, moe_rc, hq, hd);
    const int rc = ls1_chk("moe gate/up rows fold");
    if (rc != SUPERROC_FP4_OK) return rc;
    return ls1_launch_down_rows_side_norm(qtype, down, superroc_fp4_row_bytes(qtype, n_ff), ids_d, weights_d,
                                          hq, hd, y, rows, n_used, n_expert, k, n_ff, moe_rc, *end, stream);
}

// expert_ffn_dev_impl called once per row: same dots, same 64-thread reduction, same slot
// order. Refused with SUPERROC_FP4_ERR_ARG (so the caller falls back to its per-row loop) when
// the geometry is not one this kernel covers, or the set has no moe_rc to report a bad id into.
extern "C" int superroc_fp4_expert_ffn_dev_batch(
        int qtype, const void * gate, const void * up, const void * down,
        const float * x, const int * ids_d, const float * weights_d,
        int rows, int n_used, int n_expert, int k, int n_ff, float limit, float * y,
        hipStream_t stream, int quantize_x) {
    return expert_ffn_dev_batch_impl2(qtype, gate, up, down, x, ids_d, weights_d, rows, n_used, n_expert,
                                      k, n_ff, limit, y, stream, quantize_x,
                                      MoeAct::kSwiglu, 0, 0.0f, 0.0f, 2);
}

// Merged gate_up + SITU over `rows` rows of one layer in one launch per stage.
// Bit-identical to calling superroc_fp4_expert_ffn_dev_situ once per row.
extern "C" int superroc_fp4_expert_ffn_dev_batch_situ(
        int qtype, const void * gate_up, const void * down,
        const float * x, const int * ids_d, const float * weights_d,
        int rows, int n_used, int n_expert, int k, int n_ff, float beta, float lb, float * y,
        hipStream_t stream, int quantize_x) {
    if (!gate_up) return SUPERROC_FP4_ERR_ARG;
    return expert_ffn_dev_batch_impl2(qtype, gate_up, gate_up, down, x, ids_d, weights_d, rows, n_used, n_expert,
                                      k, n_ff, 0.0f, y, stream, quantize_x,
                                      MoeAct::kSitu, 2 * n_ff, beta, lb, 1);
}

extern "C" int superroc_fp4_expert_ffn_dev_batch_situ_xq(
        int qtype, const void * gate_up, const void * down,
        const int8_t *xq, const float *xd, const int *ids_d, const float *weights_d,
        int rows, int n_used, int n_expert, int k, int n_ff, float beta, float lb, float *y,
        hipStream_t stream) {
    if (!gate_up || xq == nullptr || xd == nullptr) return SUPERROC_FP4_ERR_ARG;
    return expert_ffn_dev_batch_impl2(qtype, gate_up, gate_up, down, nullptr, ids_d, weights_d, rows, n_used,
                                      n_expert, k, n_ff, 0.0f, y, stream, 0,
                                      MoeAct::kSitu, 2 * n_ff, beta, lb, 1, xq, xd);
}

// ---- union_situ: distinct-expert MoE for R = 1..8 rows.
//
// Same inputs and output as superroc_fp4_expert_ffn_dev_batch_situ,
// bit-identical y. Each distinct expert's gate_up/down rows are read ONCE per
// step: a plan kernel lists the distinct experts and their (row, slot) pairs,
// the gate/up kernel replays the wave kernel's per-lane even/odd accumulation
// and ls1_row_sum per pair with the pair loop inside the walk step (one
// weight-block load serves every pair of the chunk), the down kernel
// materialises unweighted per-(pair, c) partials the same way, and a combine
// kernel folds the slots in the down kernel's ascending slot order with its
// weight multiply. The fold is exact because the down kernel multiplies the
// weights only after the complete per-slot K reduction (NOTES-v1.md 1b).
enum { kUnionPlanHead = 129, kUnionPlanStride = 64,
       kUnionPlanInts = 129 + 64 * 64, kUnionChunk = 8 };

// One block builds the step plan: plan[0] = D, plan[1+d] = expert id,
// plan[65+d] = pair count, plan[129+d*64+i] = packed f = row*n_used+slot in
// ascending (row, slot) order (f ascending because the scan is over f).
// rows*n_used <= 64, so one block's shared word per pair suffices. A bad id
// sets *rc and is clamped to expert 0, the same row the batch kernels would
// have dotted.
__global__ void superroc_fp4_k_moe_union_plan(const int *ids, int rows, int n_used,
                                              int n_expert, int *plan, int *rc) {
    __shared__ int s_ids[64];
    const int tid = (int)threadIdx.x;
    const int npairs = rows * n_used;
    if (tid < npairs) {
        s_ids[tid] = ids[tid];
    }
    __syncthreads();
    if (tid != 0) {
        return;
    }
    int D = 0;
    for (int f = 0; f < npairs; ++f) {
        int id = s_ids[f];
        if (id < 0 || id >= n_expert) {
            *rc = SUPERROC_FP4_ERR_ARG;
            id = 0;
        }
        int d = -1;
        for (int i = 0; i < D; ++i) {
            if (plan[1 + i] == id) {
                d = i;
                break;
            }
        }
        if (d < 0) {
            d = D++;
            plan[1 + d] = id;
            plan[65 + d] = 0;
        }
        const int c = plan[65 + d];
        plan[kUnionPlanHead + d * kUnionPlanStride + c] = f;
        plan[65 + d] = c + 1;
    }
    plan[0] = D;
}

// Gate/up over the plan. Wave (d, j) owns output row j of distinct expert d
// and replays superroc_fp4_k_moe_gate_up_situ_wave per pair: per-lane
// even/odd accumulators in ascending qb order, ls1_row_sum, situ_elem, and
// the batch hs layout hs[(row*n_used+slot)*n_ff+j]. The pair loop sits INSIDE
// the walk step, so each gate/up block is loaded once per chunk of up to
// kUnionChunk pairs (chunking bounds the register file when one expert
// serves many pairs). FP4 hoists ls1_load_blk32 out of the pair loop, which
// is what ls1_verify_dot2<1> does per call; Q8 dots per pair with the same
// products in the same ascending-qb order as the batch gate.
__global__ void superroc_fp4_k_moe_gate_up_situ_union(
        int qtype, const uint8_t *gate_up, size_t rb_k,
        const int8_t *xq, const float *xd, float *hs, float beta, float lb,
        int n_ff, int expert_rows, int n_used, int k, int npairs,
        const int *plan) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int lane = (int)threadIdx.x & 31;
    const int sub = (int)(threadIdx.x >> 5);
    const int nwarps = (int)blockDim.x >> 5;
    const int D = plan[0];
    const int maxwaves = npairs * n_ff;
    const int stride = (int)gridDim.x * nwarps;
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k >> 5;
    const int nsteps = nblk >> 5;
    const int tail = nblk & 31;
    const bool fp4 = (qtype == SUPERROC_FP4_Q4_0_ROCMFP4 ||
                      qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST);
    for (int w = (int)blockIdx.x * nwarps + sub; w < maxwaves; w += stride) {
        const int d = w / n_ff;
        const int j = w - d * n_ff;
        if (d >= D) {
            continue;
        }
        const int e = plan[1 + d];
        const int P = plan[65 + d];
        const size_t gbase = ((size_t)e * (size_t)expert_rows + (size_t)j) * rb_k;
        const size_t ubase = ((size_t)e * (size_t)expert_rows + (size_t)n_ff + (size_t)j) * rb_k;
        for (int c0 = 0; c0 < P; c0 += kUnionChunk) {
            const int C = (P - c0 < kUnionChunk) ? (P - c0) : kUnionChunk;
            int prow[kUnionChunk];
            int pslot[kUnionChunk];
            float eg[kUnionChunk];
            float eu[kUnionChunk];
            float og[kUnionChunk];
            float ou[kUnionChunk];
            for (int i = 0; i < C; ++i) {
                const int f = plan[kUnionPlanHead + d * kUnionPlanStride + c0 + i];
                prow[i] = f / n_used;
                pslot[i] = f - prow[i] * n_used;
                eg[i] = 0.f;
                eu[i] = 0.f;
                og[i] = 0.f;
                ou[i] = 0.f;
            }
            int c = 0;
            for (; c + 1 < nsteps; c += 2) {
                {
                    const int qb = lane + (c << 5);
                    if (fp4) {
                        const ls1_blk32 cg = ls1_load_blk32(qtype, gate_up + gbase + (size_t)qb * (size_t)tsz);
                        const ls1_blk32 cu = ls1_load_blk32(qtype, gate_up + ubase + (size_t)qb * (size_t)tsz);
                        for (int i = 0; i < C; ++i) {
                            const int8_t *xqp = xq + (size_t)prow[i] * (size_t)k + (size_t)qb * 32;
                            const float xdp = xd[(size_t)prow[i] * (size_t)nblk + (size_t)qb];
                            eg[i] += ls1_dot_blk32(cg, xqp, xdp);
                            eu[i] += ls1_dot_blk32(cu, xqp, xdp);
                        }
                    } else {
                        for (int i = 0; i < C; ++i) {
                            const int8_t *xqp = xq + (size_t)prow[i] * (size_t)k + (size_t)qb * 32;
                            const float xdp = xd[(size_t)prow[i] * (size_t)nblk + (size_t)qb];
                            eg[i] += ls1_dot_fp4_blk32_q8(qtype, gate_up + gbase + (size_t)qb * (size_t)tsz,
                                                         xqp, xdp);
                            eu[i] += ls1_dot_fp4_blk32_q8(qtype, gate_up + ubase + (size_t)qb * (size_t)tsz,
                                                         xqp, xdp);
                        }
                    }
                }
                {
                    const int qb = lane + ((c + 1) << 5);
                    if (fp4) {
                        const ls1_blk32 cg = ls1_load_blk32(qtype, gate_up + gbase + (size_t)qb * (size_t)tsz);
                        const ls1_blk32 cu = ls1_load_blk32(qtype, gate_up + ubase + (size_t)qb * (size_t)tsz);
                        for (int i = 0; i < C; ++i) {
                            const int8_t *xqp = xq + (size_t)prow[i] * (size_t)k + (size_t)qb * 32;
                            const float xdp = xd[(size_t)prow[i] * (size_t)nblk + (size_t)qb];
                            og[i] += ls1_dot_blk32(cg, xqp, xdp);
                            ou[i] += ls1_dot_blk32(cu, xqp, xdp);
                        }
                    } else {
                        for (int i = 0; i < C; ++i) {
                            const int8_t *xqp = xq + (size_t)prow[i] * (size_t)k + (size_t)qb * 32;
                            const float xdp = xd[(size_t)prow[i] * (size_t)nblk + (size_t)qb];
                            og[i] += ls1_dot_fp4_blk32_q8(qtype, gate_up + gbase + (size_t)qb * (size_t)tsz,
                                                         xqp, xdp);
                            ou[i] += ls1_dot_fp4_blk32_q8(qtype, gate_up + ubase + (size_t)qb * (size_t)tsz,
                                                         xqp, xdp);
                        }
                    }
                }
            }
            if (c < nsteps) {
                const int qb = lane + (c << 5);
                if (fp4) {
                    const ls1_blk32 cg = ls1_load_blk32(qtype, gate_up + gbase + (size_t)qb * (size_t)tsz);
                    const ls1_blk32 cu = ls1_load_blk32(qtype, gate_up + ubase + (size_t)qb * (size_t)tsz);
                    for (int i = 0; i < C; ++i) {
                        const int8_t *xqp = xq + (size_t)prow[i] * (size_t)k + (size_t)qb * 32;
                        const float xdp = xd[(size_t)prow[i] * (size_t)nblk + (size_t)qb];
                        eg[i] += ls1_dot_blk32(cg, xqp, xdp);
                        eu[i] += ls1_dot_blk32(cu, xqp, xdp);
                    }
                } else {
                    for (int i = 0; i < C; ++i) {
                        const int8_t *xqp = xq + (size_t)prow[i] * (size_t)k + (size_t)qb * 32;
                        const float xdp = xd[(size_t)prow[i] * (size_t)nblk + (size_t)qb];
                        eg[i] += ls1_dot_fp4_blk32_q8(qtype, gate_up + gbase + (size_t)qb * (size_t)tsz,
                                                     xqp, xdp);
                        eu[i] += ls1_dot_fp4_blk32_q8(qtype, gate_up + ubase + (size_t)qb * (size_t)tsz,
                                                     xqp, xdp);
                    }
                }
                ++c;
            }
            if (tail != 0 && lane < tail) {
                const int qb = lane + (c << 5);
                if ((c & 1) == 0) {
                    if (fp4) {
                        const ls1_blk32 cg = ls1_load_blk32(qtype, gate_up + gbase + (size_t)qb * (size_t)tsz);
                        const ls1_blk32 cu = ls1_load_blk32(qtype, gate_up + ubase + (size_t)qb * (size_t)tsz);
                        for (int i = 0; i < C; ++i) {
                            const int8_t *xqp = xq + (size_t)prow[i] * (size_t)k + (size_t)qb * 32;
                            const float xdp = xd[(size_t)prow[i] * (size_t)nblk + (size_t)qb];
                            eg[i] += ls1_dot_blk32(cg, xqp, xdp);
                            eu[i] += ls1_dot_blk32(cu, xqp, xdp);
                        }
                    } else {
                        for (int i = 0; i < C; ++i) {
                            const int8_t *xqp = xq + (size_t)prow[i] * (size_t)k + (size_t)qb * 32;
                            const float xdp = xd[(size_t)prow[i] * (size_t)nblk + (size_t)qb];
                            eg[i] += ls1_dot_fp4_blk32_q8(qtype, gate_up + gbase + (size_t)qb * (size_t)tsz,
                                                         xqp, xdp);
                            eu[i] += ls1_dot_fp4_blk32_q8(qtype, gate_up + ubase + (size_t)qb * (size_t)tsz,
                                                         xqp, xdp);
                        }
                    }
                } else {
                    if (fp4) {
                        const ls1_blk32 cg = ls1_load_blk32(qtype, gate_up + gbase + (size_t)qb * (size_t)tsz);
                        const ls1_blk32 cu = ls1_load_blk32(qtype, gate_up + ubase + (size_t)qb * (size_t)tsz);
                        for (int i = 0; i < C; ++i) {
                            const int8_t *xqp = xq + (size_t)prow[i] * (size_t)k + (size_t)qb * 32;
                            const float xdp = xd[(size_t)prow[i] * (size_t)nblk + (size_t)qb];
                            og[i] += ls1_dot_blk32(cg, xqp, xdp);
                            ou[i] += ls1_dot_blk32(cu, xqp, xdp);
                        }
                    } else {
                        for (int i = 0; i < C; ++i) {
                            const int8_t *xqp = xq + (size_t)prow[i] * (size_t)k + (size_t)qb * 32;
                            const float xdp = xd[(size_t)prow[i] * (size_t)nblk + (size_t)qb];
                            og[i] += ls1_dot_fp4_blk32_q8(qtype, gate_up + gbase + (size_t)qb * (size_t)tsz,
                                                         xqp, xdp);
                            ou[i] += ls1_dot_fp4_blk32_q8(qtype, gate_up + ubase + (size_t)qb * (size_t)tsz,
                                                         xqp, xdp);
                        }
                    }
                }
            }
            // Reduce on all lanes (the wavefront reduction needs every lane
            // active), store on lane 0 -- the R=1 order.
            for (int i = 0; i < C; ++i) {
                const float g = ls1_row_sum(eg[i], og[i], nblk);
                const float u = ls1_row_sum(eu[i], ou[i], nblk);
                if (lane == 0) {
                    hs[((size_t)prow[i] * (size_t)n_used + (size_t)pslot[i]) * (size_t)n_ff + (size_t)j] =
                        superroc_fp4_situ_elem(g, u, beta, lb);
                }
            }
        }
    }
}

// Down over the plan: wave (d, c) loads down row c of distinct expert d ONCE
// per chunk and dots it against every pair's Q8 hs with the down kernel's
// per-slot arithmetic (ascending qb, ls1_warp_sum), writing UNWEIGHTED
// per-(pair, c) partials. NOTE: no fp-contract pragma, matching the down
// kernels, so the combine below contracts identically.
__global__ void superroc_fp4_k_moe_down_union_rows(
        int qtype, const uint8_t *down, size_t rb_ff,
        const int8_t *hq, const float *hd, float *partial,
        int n_ff, int k, int npairs, const int *plan) {
    const int lane = (int)threadIdx.x & 31;
    const int sub = (int)(threadIdx.x >> 5);
    const int nwarps = (int)blockDim.x >> 5;
    const int D = plan[0];
    const int maxwaves = npairs * k;
    const int stride = (int)gridDim.x * nwarps;
    const int tsz = superroc_fp4_type_size(qtype);
    const int nb = n_ff >> 5;
    const bool fp4 = (qtype == SUPERROC_FP4_Q4_0_ROCMFP4 ||
                      qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST);
    for (int w = (int)blockIdx.x * nwarps + sub; w < maxwaves; w += stride) {
        const int d = w / k;
        const int c = w - d * k;
        if (d >= D) {
            continue;
        }
        const int e = plan[1 + d];
        const int P = plan[65 + d];
        const size_t base = ((size_t)e * (size_t)k + (size_t)c) * rb_ff;
        for (int c0 = 0; c0 < P; c0 += kUnionChunk) {
            const int C = (P - c0 < kUnionChunk) ? (P - c0) : kUnionChunk;
            int pf[kUnionChunk];
            float part[kUnionChunk];
            for (int i = 0; i < C; ++i) {
                pf[i] = plan[kUnionPlanHead + d * kUnionPlanStride + c0 + i];
                part[i] = 0.f;
            }
            for (int qb = lane; qb < nb; qb += 32) {
                if (fp4) {
                    const ls1_blk32 cb = ls1_load_blk32(qtype, down + base + (size_t)qb * (size_t)tsz);
                    for (int i = 0; i < C; ++i) {
                        const size_t hss = (size_t)pf[i];
                        part[i] += ls1_dot_blk32(cb, hq + hss * (size_t)n_ff + (size_t)qb * 32,
                                                hd[hss * (size_t)nb + (size_t)qb]);
                    }
                } else {
                    for (int i = 0; i < C; ++i) {
                        const size_t hss = (size_t)pf[i];
                        part[i] += ls1_dot_fp4_blk32_q8(qtype, down + base + (size_t)qb * (size_t)tsz,
                                                       hq + hss * (size_t)n_ff + (size_t)qb * 32,
                                                       hd[hss * (size_t)nb + (size_t)qb]);
                    }
                }
            }
            for (int i = 0; i < C; ++i) {
                const float p = ls1_warp_sum(part[i]);
                if (lane == 0) {
                    partial[(size_t)pf[i] * (size_t)k + (size_t)c] = p;
                }
            }
        }
    }
}

// Slot fold in exactly the down kernel's order and with its weight multiply:
// acc = 0, ascending s, acc += weights_t[s] * partial. Same (absent)
// fp-contract pragma as the down kernels. NOTE: no fp-contract pragma here
// either, matching superroc_fp4_k_moe_down_weighted_rows_r.
__global__ void superroc_fp4_k_moe_down_union_combine(
        const float *partial, const float *weights, float *y,
        int rows, int n_used, int k) {
    const int jt = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (jt >= rows * k) {
        return;
    }
    const int t = jt / k;
    const int c = jt - t * k;
    float acc = 0.f;
    for (int s = 0; s < n_used; ++s) {
        acc += weights[(size_t)t * (size_t)n_used + (size_t)s] *
               partial[((size_t)t * (size_t)n_used + (size_t)s) * (size_t)k + (size_t)c];
    }
    y[jt] = acc;
}

static int moe_union_grow_bytes(void **p, size_t *cap, size_t need, hipStream_t stream) {
    if (need <= *cap && *p != nullptr) return SUPERROC_FP4_OK;
    if (hipStreamSynchronize(stream) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
    if (*p != nullptr && hipFree(*p) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
    *p = nullptr;
    *cap = 0;
    if (hipMalloc(p, need) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
    *cap = need;
    return SUPERROC_FP4_OK;
}

// Union over the step's distinct experts: bit-identical to
// superroc_fp4_expert_ffn_dev_batch_situ with the same arguments, reading
// each distinct expert's gate_up/down rows once. Refused with
// SUPERROC_FP4_ERR_ARG (the caller falls back to its per-row loop) when the
// geometry is not covered; a refusal has queued nothing that is read.
static int union_situ_impl2(
        int qtype, const void *gate_up, const void *down,
        const float *x, const int *ids_d, const float *weights_d,
        int rows, int n_used, int n_expert, int k, int n_ff,
        float beta, float lb, float *y,
        hipStream_t stream, int quantize_x,
        const int8_t *xq_ext, const float *xd_ext) {
    const size_t rb_k = superroc_fp4_row_bytes(qtype, k);
    const size_t rb_ff = superroc_fp4_row_bytes(qtype, n_ff);
    const bool has_xq = (xq_ext != nullptr && xd_ext != nullptr);
    if (!gate_up || !down || (!x && !has_xq) || !ids_d || !weights_d || !y) return SUPERROC_FP4_ERR_ARG;
    if (qtype != SUPERROC_FP4_Q4_0_ROCMFP4 && qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST &&
        qtype != SUPERROC_FP4_Q8_0) return SUPERROC_FP4_ERR_ARG;
    if (rb_k == 0 || rb_ff == 0 || rows < 1 || rows > 8 || n_used <= 0 ||
        n_expert <= 0 || k <= 0 || n_ff <= 0) return SUPERROC_FP4_ERR_ARG;
    if ((k % 32) != 0 || (n_ff % 32) != 0 || !ls1_variant_down()) return SUPERROC_FP4_ERR_ARG;
    const int npairs = rows * n_used;
    if (npairs > 64) return SUPERROC_FP4_ERR_ARG;
    const int set = superroc_fp4_slots_for_stream_at(stream, __func__, (long)k, false);
    if (set < 0) return set;
    int *moe_rc = nullptr;
    {
        SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
        std::lock_guard<std::mutex> lk(mgr.mu);
        moe_rc = mgr.sets[(size_t)set].moe_rc;
    }
    if (moe_rc == nullptr) return SUPERROC_FP4_ERR_ARG;
    const size_t nn = (size_t)npairs * (size_t)n_ff;
    const int total_k = rows * k;
    const int expert_rows = 2 * n_ff;
    int8_t *xq = nullptr;
    float *xd = nullptr;
    int8_t *hq = nullptr;
    float *hd = nullptr;
    float *hs = nullptr;
    int *uplan = nullptr;
    float *upart = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_moe_batch_mu);
        MoeBatchBuffers & B = g_moe_batch[set];
        if (xq_ext != nullptr && xd_ext != nullptr) {
            // rows fold: no B.xq growth; the caller holds the quant.
        } else if (quantize_x) {
            int rc = moe_batch_grow_q8(&B.xq, &B.xd, &B.x_cap, total_k, stream);
            if (rc != SUPERROC_FP4_OK) return rc;
        } else if (B.xq == nullptr || B.x_cap < total_k) {
            return SUPERROC_FP4_ERR_ARG;
        }
        int rc = moe_batch_grow_q8(&B.hq, &B.hd, &B.h_cap, (int)nn, stream);
        if (rc != SUPERROC_FP4_OK) return rc;
        if (nn > B.hs_cap || B.hs == nullptr) {
            if (hipStreamSynchronize(stream) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
            if (B.hs != nullptr && hipFree(B.hs) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
            B.hs = nullptr;
            B.hs_cap = 0;
            if (hipMalloc((void **)&B.hs, nn * sizeof(float)) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
            B.hs_cap = nn;
        }
        rc = moe_union_grow_bytes((void **)&B.uplan, &B.uplan_cap,
                                  (size_t)kUnionPlanInts * sizeof(int) + SUPERROC_FP4_TAIL_PAD,
                                  stream);
        if (rc != SUPERROC_FP4_OK) return rc;
        rc = moe_union_grow_bytes((void **)&B.upart, &B.upart_cap,
                                  (size_t)npairs * (size_t)k * sizeof(float) + SUPERROC_FP4_TAIL_PAD,
                                  stream);
        if (rc != SUPERROC_FP4_OK) return rc;
        if (xq_ext != nullptr && xd_ext != nullptr) {
            // rows fold: the caller holds the rows input Q8_1 already.
            xq = const_cast<int8_t *>(xq_ext);
            xd = const_cast<float *>(xd_ext);
        } else {
            xq = B.xq;
            xd = B.xd;
        }
        hq = B.hq;
        hd = B.hd;
        hs = B.hs;
        uplan = B.uplan;
        upart = B.upart;
    }
    const int threads = 256;
    if (xq_ext != nullptr && xd_ext != nullptr) {
        // rows fold: the caller holds the rows input Q8_1 already.
    } else if (quantize_x) {
        const int nb = total_k / 32;
        superroc_fp4_k_q8_1_quant<<<(nb + threads - 1) / threads, threads, 0, stream>>>(x, xq, xd, nb);
        int rc = ls1_chk("moe union quant x");
        if (rc != SUPERROC_FP4_OK) return rc;
    }
    superroc_fp4_k_moe_union_plan<<<1, 64, 0, stream>>>(ids_d, rows, n_used, n_expert, uplan, moe_rc);
    {
        int rc = ls1_chk("moe union plan");
        if (rc != SUPERROC_FP4_OK) return rc;
    }
    // QFOLD_MOE: with the switch on and 32-aligned geometry the fold gate
    // computes the union hs with the R=1 wave body (bit-identical) and writes
    // the MOE_H Q8_1 itself, so the standalone h-quant below is skipped.
    const bool fp4 = (qtype == SUPERROC_FP4_Q4_0_ROCMFP4 || qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST);
    bool folded_h = false;
    {
        if (fp4 && ls1_qfold_moe() && (nn % 32) == 0 && (n_ff % 32) == 0) {
            const int grid_f = (int) (nn / 32);
            superroc_fp4_k_moe_gate_up_situ_union_fold<<<(unsigned) grid_f, 256, 0, stream>>>(
                qtype, (const uint8_t *)gate_up, rb_k, ids_d, xq, xd, hs, beta, lb,
                n_ff, expert_rows, n_used, n_expert, k, npairs, moe_rc, hq, hd);
            folded_h = true;
            int rc = ls1_chk("moe union gate/up fold");
            if (rc != SUPERROC_FP4_OK) return rc;
        } else {
            const int nwarps = 8;
            superroc_fp4_k_moe_gate_up_situ_union<<<(unsigned)ls1_gemv_blocks(npairs * n_ff, nwarps),
                                                  (unsigned)nwarps * 32, 0, stream>>>(
                qtype, (const uint8_t *)gate_up, rb_k, xq, xd, hs, beta, lb,
                n_ff, expert_rows, n_used, k, npairs, uplan);
            int rc = ls1_chk("moe union gate/up");
            if (rc != SUPERROC_FP4_OK) return rc;
        }
    }
    if (!folded_h) {
        const int nbh = (int)(nn / 32);
        superroc_fp4_k_q8_1_quant<<<(nbh + threads - 1) / threads, threads, 0, stream>>>(hs, hq, hd, nbh);
        int rc = ls1_chk("moe union quant h");
        if (rc != SUPERROC_FP4_OK) return rc;
    }
    {
        const int nwarps = 16;
        superroc_fp4_k_moe_down_union_rows<<<(unsigned)ls1_gemv_blocks(npairs * k, nwarps),
                                             (unsigned)nwarps * 32, 0, stream>>>(
            qtype, (const uint8_t *)down, rb_ff, hq, hd, upart, n_ff, k, npairs, uplan);
        int rc = ls1_chk("moe union down rows");
        if (rc != SUPERROC_FP4_OK) return rc;
    }
    {
        const int total = rows * k;
        superroc_fp4_k_moe_down_union_combine<<<(unsigned)((total + threads - 1) / threads),
                                                (unsigned)threads, 0, stream>>>(
            upart, weights_d, y, rows, n_used, k);
        int rc = ls1_chk("moe union combine");
        if (rc != SUPERROC_FP4_OK) return rc;
    }
    return SUPERROC_FP4_OK;
}

extern "C" int superroc_fp4_expert_ffn_dev_union_situ(
        int qtype, const void *gate_up, const void *down,
        const float *x, const int *ids_d, const float *weights_d,
        int rows, int n_used, int n_expert, int k, int n_ff,
        float beta, float lb, float *y,
        hipStream_t stream, int quantize_x) {
    return union_situ_impl2(qtype, gate_up, down, x, ids_d, weights_d, rows,
                            n_used, n_expert, k, n_ff, beta, lb, y, stream,
                            quantize_x, nullptr, nullptr);
}

extern "C" int superroc_fp4_expert_ffn_dev_union_situ_xq(
        int qtype, const void *gate_up, const void *down, const int8_t *xq,
        const float *xd, const int *ids_d, const float *weights_d, int rows,
        int n_used, int n_expert, int k, int n_ff, float beta, float lb, float *y,
        hipStream_t stream) {
    // xq/xd layout is the union input's: rows rows of k codes/scales.
    if (xq == nullptr || xd == nullptr) return SUPERROC_FP4_ERR_ARG;
    return union_situ_impl2(qtype, gate_up, down, nullptr, ids_d, weights_d, rows,
                            n_used, n_expert, k, n_ff, beta, lb, y, stream,
                            0, xq, xd);
}

// The union path's plan on its own: distinct experts in first-seen order with
// each expert's (row, slot) pairs. Device only, no upload.
extern "C" int superroc_fp4_moe_union_plan_only(
        const int *ids_d, int rows, int n_used, int n_expert, int *plan_d,
        int *rc_d, hipStream_t stream) {
    if (ids_d == nullptr || plan_d == nullptr || rc_d == nullptr) {
        return SUPERROC_FP4_ERR_ARG;
    }
    if (rows < 1 || rows > 8 || n_used <= 0 || n_used > 8 ||
        rows * n_used > 64) {
        return SUPERROC_FP4_ERR_ARG;
    }
    superroc_fp4_k_moe_union_plan<<<1, 64, 0, stream>>>(
        ids_d, rows, n_used, n_expert, plan_d, rc_d);
    return ls1_chk("moe union plan (plan_only)");
}

// The union path's combine on its own: the weighted sum over each row's experts.
extern "C" int superroc_fp4_moe_union_combine_only(
        const float *partial, const float *weights_d, float *y, int rows,
        int n_used, int k, hipStream_t stream) {
    if (partial == nullptr || weights_d == nullptr || y == nullptr) {
        return SUPERROC_FP4_ERR_ARG;
    }
    if (rows < 1 || rows > 8 || n_used <= 0 || n_used > 8 ||
        (k % 32) != 0) {
        return SUPERROC_FP4_ERR_ARG;
    }
    const int total = rows * k;
    superroc_fp4_k_moe_down_union_combine<<<(
        (unsigned)((total + 255) / 256)), 256, 0, stream>>>(
        partial, weights_d, y, rows, n_used, k);
    return ls1_chk("moe union combine (combine_only)");
}

// Records of a wider round (defined with the wide verify kernels below): the same record format as
// superroc_fp4_k_moe_group_small for up to 32 * Planes slots, in no particular order. gate_up_all and down_all
// write by slot, so the order does not reach a value.
template <bool SplitFans, unsigned Planes>
__global__ void q4_batch_plan128(const int * ids, int slots, unsigned long long * rec, float * ones, int * rc);

// Records of a round of up to 64 slots and 256 experts, the same bytes as superroc_fp4_k_moe_group_small, without
// one thread that walks the list while the others wait.
static void launch_plan65(const int * ids, int slots, int experts, unsigned long long * rec, int * rc, hipStream_t stream);

// the routed experts and the shared expert of a verify round in one launch per stage, and the
// shared combine folded into the down launch. Refused with SUPERROC_FP4_ERR_ARG (the caller falls back to
// its per-row loop) unless the geometry is one this covers and the set has a moe_rc to report a bad id
// into. Bit-identical to superroc_fp4_expert_ffn_dev + superroc_fp4_expert_ffn_dev_xq + the combine.
static void moe_ordered_gate_up(bool fast, const void * gate, const void * up, const void * gate_s, const void * up_s,
                                const unsigned long long * recs, const int8_t * xq, const float * xd, float * hs, float limit,
                                int rows, int n_used, hipStream_t stream);
static void moe_ordered_down(bool fast, const void * down, const void * down_s, const unsigned long long * recs,
                             const int8_t * hq, const float * hd, const float * weights, const float * sig, float * part,
                             float * out, int rows, int n_used, hipStream_t stream);
extern "C" int superroc_fp4_expert_ffn_dev_batch_all(
        int qtype, const void * gate, const void * up, const void * down,
        const void * gate_s, const void * up_s, const void * down_s,
        const float * x, const int * ids_d, const float * weights_d, const float * sig_d,
        int rows, int n_used, int n_expert, int k, int n_ff, int n_ff_s, float limit, float * out,
        hipStream_t stream, superroc_fp4_moe_round * round) {
    if (round) round->parts = nullptr;
    const size_t rb_k = superroc_fp4_row_bytes(qtype, k);
    const size_t rb_ff = superroc_fp4_row_bytes(qtype, n_ff);
    const size_t rb_ff_s = superroc_fp4_row_bytes(qtype, n_ff_s);
    if (!gate || !up || !down || !gate_s || !up_s || !down_s || !x || !ids_d || !weights_d || !sig_d || !out) return SUPERROC_FP4_ERR_ARG;
    if (qtype != SUPERROC_FP4_Q4_0_ROCMFP4 && qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST) return SUPERROC_FP4_ERR_ARG;
    if (rb_k == 0 || rb_ff == 0 || rb_ff_s == 0 || rows < 2 || rows > 32 || n_used <= 0 || n_used > 8 || n_expert <= 0 || k <= 0 || n_ff <= 0 || n_ff_s <= 0) return SUPERROC_FP4_ERR_ARG;
    if ((k % 32) != 0 || (n_ff % 64) != 0 || (n_ff_s % 64) != 0 || !ls1_variant_down()) return SUPERROC_FP4_ERR_ARG;
    // More than 8 rows come from several requests; their plan covers ids below 256.
    const bool wide = rows > 8;
    if (wide && n_expert > 256) return SUPERROC_FP4_ERR_ARG;
    const int set = superroc_fp4_slots_for_stream_at(stream, __func__, (long) k, false);
    if (set < 0) return set;
    int * moe_rc = nullptr;
    {
        SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
        std::lock_guard<std::mutex> lk(mgr.mu);
        moe_rc = mgr.sets[(size_t) set].moe_rc;
    }
    if (moe_rc == nullptr) return SUPERROC_FP4_ERR_ARG;
    const int n_slots = rows * n_used;
    const size_t nr = (size_t) n_slots * (size_t) n_ff;
    const size_t nn = nr + (size_t) rows * (size_t) n_ff_s;
    const int total_k = rows * k;
    // The ordered kernels cover the 2048-wide family's shape, the general ones every other.
    const bool ordered = k == 2048 && n_ff == 512 && n_ff_s == 512;
    float * part = nullptr;
    int8_t * xq = nullptr; float * xd = nullptr; int8_t * hq = nullptr; float * hd = nullptr; float * hs = nullptr; unsigned long long * rec = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_moe_batch_mu);
        MoeBatchBuffers & B = g_moe_batch[set];
        int rc = moe_batch_grow_q8(&B.xq, &B.xd, &B.x_cap, total_k, stream);
        if (rc != SUPERROC_FP4_OK) return rc;
        rc = moe_batch_grow_q8(&B.hq, &B.hd, &B.h_cap, (int) nn, stream);
        if (rc != SUPERROC_FP4_OK) return rc;
        if (nn > B.hs_cap || B.hs == nullptr) {
            if (hipStreamSynchronize(stream) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
            if (B.hs != nullptr && hipFree(B.hs) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
            B.hs = nullptr; B.hs_cap = 0;
            if (hipMalloc((void **) &B.hs, nn * sizeof(float)) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
            B.hs_cap = nn;
        }
        if (B.rec == nullptr && hipMalloc((void **) &B.rec, 129 * sizeof(unsigned long long)) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
        if (wide && B.rec_wide == nullptr &&
            hipMalloc((void **) &B.rec_wide, 257 * sizeof(unsigned long long) + 32 * sizeof(float)) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
        if (ordered) {
            const size_t want = (size_t) (n_slots + rows) * 2048;
            if (want > B.part_cap || B.part == nullptr) {
                if (hipStreamSynchronize(stream) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
                if (B.part != nullptr && hipFree(B.part) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
                B.part = nullptr; B.part_cap = 0;
                if (hipMalloc((void **) &B.part, want * sizeof(float)) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
                B.part_cap = want;
            }
            part = B.part;
        }
        xq = B.xq; xd = B.xd; hq = B.hq; hd = B.hd; hs = B.hs; rec = wide ? B.rec_wide : B.rec;
    }
    const int threads = 256;
    const int nbx = total_k / 32;
    const bool given = round != nullptr && round->xq != nullptr && round->xd != nullptr;
    const int8_t * rows_q = given ? round->xq : xq;
    const float * rows_d = given ? round->xd : xd;
    int rc = SUPERROC_FP4_OK;
    if (!given) {
        superroc_fp4_k_q8_1_quant<<<(nbx + threads - 1) / threads, threads, 0, stream>>>(x, xq, xd, nbx);
        rc = ls1_chk("moe all quant x");
        if (rc != SUPERROC_FP4_OK) return rc;
    }
    if (!wide && n_expert <= 256) {
        launch_plan65(ids_d, n_slots, n_expert, rec, moe_rc, stream);
    } else if (!wide) {
        superroc_fp4_k_moe_group_small<<<1, 128, 0, stream>>>(ids_d, n_slots, n_expert, rec, moe_rc);
    } else if (n_slots <= 128) {
        q4_batch_plan128<false, 4><<<1, 128, 0, stream>>>(ids_d, n_slots, rec, reinterpret_cast<float *>(rec + 257), moe_rc);
    } else {
        q4_batch_plan128<false, 8><<<1, 256, 0, stream>>>(ids_d, n_slots, rec, reinterpret_cast<float *>(rec + 257), moe_rc);
    }
    rc = ls1_chk("moe all group");
    if (rc != SUPERROC_FP4_OK) return rc;
    if (ordered) {
        const bool fast = qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
        moe_ordered_gate_up(fast, gate, up, gate_s, up_s, rec, rows_q, rows_d, hs, limit, rows, n_used, stream);
        rc = ls1_chk("moe ordered gate/up");
        if (rc != SUPERROC_FP4_OK) return rc;
        const int nb = (int) (nn / 32);
        superroc_fp4_k_q8_1_quant<<<(nb + threads - 1) / threads, threads, 0, stream>>>(hs, hq, hd, nb);
        const bool keep = round != nullptr && round->keep_parts;
        moe_ordered_down(fast, down, down_s, rec, hq, hd, weights_d, sig_d, part, keep ? nullptr : out, rows, n_used, stream);
        rc = ls1_chk("moe ordered down");
        if (keep && rc == SUPERROC_FP4_OK) round->parts = part;
        return rc;
    }
    const int shared_parts = (rows + 3) / 4;
    superroc_fp4_k_moe_gate_up_all<<<(unsigned) (nr + (size_t) n_ff_s * (size_t) shared_parts), 64, 0, stream>>>(
        qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k, rec,
        (const uint8_t *) gate_s, (const uint8_t *) up_s, rows_q, rows_d, hs, limit,
        rows, n_used, n_ff, n_ff_s, k);
    rc = ls1_chk("moe all gate/up");
    if (rc != SUPERROC_FP4_OK) return rc;
    const int nbh = (int) (nn / 32);
    superroc_fp4_k_q8_1_quant<<<(nbh + threads - 1) / threads, threads, 0, stream>>>(hs, hq, hd, nbh);
    rc = ls1_chk("moe all quant h");
    if (rc != SUPERROC_FP4_OK) return rc;
    const int nwarps = 8;
    if (!wide) {
        superroc_fp4_k_moe_down_all<8><<<ls1_gemv_blocks(k, nwarps), nwarps * 32, 0, stream>>>(
            qtype, (const uint8_t *) down, rb_ff, rec, weights_d,
            (const uint8_t *) down_s, rb_ff_s, sig_d, hq, hd, out, rows, n_used, k, n_ff, n_ff_s);
    } else {
        superroc_fp4_k_moe_down_all<32><<<ls1_gemv_blocks(k, nwarps), nwarps * 32, 0, stream>>>(
            qtype, (const uint8_t *) down, rb_ff, rec, weights_d,
            (const uint8_t *) down_s, rb_ff_s, sig_d, hq, hd, out, rows, n_used, k, n_ff, n_ff_s);
    }
    return ls1_chk("moe all down");
}

// Called by superroc_fp4_route once, when it allocates its status word, so that the per-token
// check below can read it without superroc_fp4_route reading it on every one of the 40 layers.
extern "C" void superroc_fp4_moe_dev_register_route_rc(int * rc_d) {
    ls1_route_rc_d = rc_d;
}

// Read the decode step's device status words -- the grouped FFN's and the router's -- and
// clear them. Call ONCE per token, after the last MoE layer, never per layer: this is the
// only blocking read in the decode path, and 40 of them is exactly what phase 3 removed.
//
// Clearing here rather than at the start of the token is deliberate: a status word that is
// only ever written on error would otherwise carry one token's failure into every token
// after it, and clearing costs nothing extra because the read is already blocking.
extern "C" int superroc_fp4_moe_dev_check_set(int set);
extern "C" int superroc_fp4_moe_dev_check_set_on_stream(int set, hipStream_t stream) {
    if (stream == nullptr) return SUPERROC_FP4_ERR_ARG;
    if (hipStreamSynchronize(stream) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
    return superroc_fp4_moe_dev_check_set(set);
}

extern "C" int superroc_fp4_moe_dev_check_set(int set) {
    int * rc_d = nullptr;
    {
        SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
        std::lock_guard<std::mutex> lk(mgr.mu);
        if (set < 0 || (size_t) set >= mgr.sets.size()) return SUPERROC_FP4_ERR_ARG;
        rc_d = mgr.sets[(size_t) set].moe_rc;
    }
    int rc = SUPERROC_FP4_OK;
    int * src[2] = {rc_d, ls1_route_rc_d};
    for (int i = 0; i < 2; ++i) {
        if (src[i] == nullptr) {
            continue;
        }
        int word = SUPERROC_FP4_OK;
        if (hipMemcpy(&word, src[i], sizeof(int), hipMemcpyDeviceToHost) != hipSuccess) {
            return SUPERROC_FP4_ERR_HIP;
        }
        if (word != SUPERROC_FP4_OK && rc == SUPERROC_FP4_OK) {
            rc = word;
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (src[i] != nullptr) {
            if (hipMemset(src[i], 0, sizeof(int)) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
        }
    }
    return rc;
}

extern "C" int superroc_fp4_moe_dev_check(void) {
    // Aggregate over every set, for callers that do not name one (Flash-Next,
    // prefill, tools). The qwen decode path names its set precisely.
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    int n = 0;
    {
        std::lock_guard<std::mutex> lk(mgr.mu);
        n = (int) mgr.sets.size();
    }
    int rc = SUPERROC_FP4_OK;
    for (int s = 0; s < n; ++s) {
        const int r = superroc_fp4_moe_dev_check_set(s);
        if (r != SUPERROC_FP4_OK && rc == SUPERROC_FP4_OK) {
            rc = r;
        }
    }
    return rc;
}

// Test-only: copy the grouped FFN's hs scratch back to the host.
extern "C" int superroc_fp4_moe_hs_peek_set(int set, float * out, int n) {
    float * hs = nullptr;
    {
        SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
        std::lock_guard<std::mutex> lk(mgr.mu);
        if (set < 0 || (size_t) set >= mgr.sets.size()) return -1;
        hs = mgr.sets[(size_t) set].moe_hs;
    }
    if (hs == nullptr || n <= 0) return -1;
    return hipMemcpy(out, hs, (size_t) n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess ? 0 : -1;
}

extern "C" int superroc_fp4_moe_hs_peek(float * out, int n) {
    return superroc_fp4_moe_hs_peek_set(0, out, n);
}

// One K-block dotted against M columns for one or two rows.
// Same arithmetic as ls1_dot_fp4_blk32_q8 per (row, column): same decode,
// same sudot4 order, same float combine. has1=false skips the second row
// (the odd-n tail pair); the guard is CTA-uniform at every call site.
// early_sums finishes every sum before the next block is loaded. Left alone the
// compiler loads all blocks first. That is faster as long as they fit in
// registers, so only kernels that would use scratch memory without it set it.
template <int M>
__device__ __forceinline__ void ls1_verify_dot2(int qtype, const uint8_t * w0, const uint8_t * w1,
                                                bool has1, const int8_t * xq, const float * xd,
                                                int k, int nblk, int tsz, int qb,
                                                float * s0, float * s1,
                                                bool early_sums = false) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    {
        const ls1_blk32 c = ls1_load_blk32(qtype, w0 + (size_t) qb * (size_t) tsz);
        const size_t xo = (size_t) qb * 32;
#pragma unroll
        for (int t = 0; t < M; ++t) {
            s0[t] += ls1_dot_blk32(c, xq + (size_t) t * (size_t) k + xo,
                                   xd[(size_t) t * (size_t) nblk + (size_t) qb]);
            if (early_sums) asm volatile("" : "+v"(s0[t]));
        }
    }
    if (has1) {
        const ls1_blk32 c = ls1_load_blk32(qtype, w1 + (size_t) qb * (size_t) tsz);
        const size_t xo = (size_t) qb * 32;
#pragma unroll
        for (int t = 0; t < M; ++t) {
            s1[t] += ls1_dot_blk32(c, xq + (size_t) t * (size_t) k + xo,
                                   xd[(size_t) t * (size_t) nblk + (size_t) qb]);
            if (early_sums) asm volatile("" : "+v"(s1[t]));
        }
    }
}

// The 64-thread walk of one pair of rows, played by one wave. At step c the wave holds
// qb = lane + 32c, and thread qb mod 64 is lane + 32(c & 1), so even and odd steps keep their own
// accumulators. Each lane still sees its blocks in ascending qb order.
template <int M>
__device__ __forceinline__ void ls1_wave_walk2(int qtype, const uint8_t * w0, const uint8_t * w1,
                                               bool has1, const int8_t * xq, const float * xd,
                                               int k, int nblk, int tsz, int lane, float * even0,
                                               float * even1, float * odd0, float * odd1,
                                               bool early_sums = false) {
    const int nsteps = nblk >> 5;
    const int tail = nblk & 31;
    int c = 0;
    for (; c + 1 < nsteps; c += 2) {
        ls1_verify_dot2<M>(qtype, w0, w1, has1, xq, xd, k, nblk, tsz, lane + (c << 5), even0, even1, early_sums);
        ls1_verify_dot2<M>(qtype, w0, w1, has1, xq, xd, k, nblk, tsz, lane + ((c + 1) << 5), odd0, odd1, early_sums);
    }
    if (c < nsteps) {
        ls1_verify_dot2<M>(qtype, w0, w1, has1, xq, xd, k, nblk, tsz, lane + (c << 5), even0, even1, early_sums);
        ++c;
    }
    // The blocks left over are the first ones of a step; c is uniform, tail too.
    if (tail != 0 && lane < tail) {
        if ((c & 1) == 0) {
            ls1_verify_dot2<M>(qtype, w0, w1, has1, xq, xd, k, nblk, tsz, lane + (c << 5), even0, even1, early_sums);
        } else {
            ls1_verify_dot2<M>(qtype, w0, w1, has1, xq, xd, k, nblk, tsz, lane + (c << 5), odd0, odd1, early_sums);
        }
    }
}

// Warp situ gate. One wave owns one (slot, row). ls1_wave_walk2 + ls1_row_sum
// is the same per-lane block order and the same two-wave add as the 64-thread
// kernel's ls1_dot_row_q8 + ls1_block_sum: for nblk = 72, lanes 0..31 hold
// blocks lane and (lane < 8 ? lane+64 : none), the odd tree holds blocks 32..63,
// and the sum is (0 + low) + high. No CTA barrier. Types 100/101 only; Q8 stays
// on the interleaved 64-thread kernel, which uses the Q8 dot.
__global__ void superroc_fp4_k_moe_gate_up_situ_wave(int qtype, const uint8_t * gate_up, size_t rb_k,
                                    const int * ids,
                                    const int8_t * xq, const float * xd,
                                    float * hs, float beta, float lb,
                                    int n_ff, int expert_rows, int n_used, int n_expert, int k, int * rc) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int lane = (int) threadIdx.x & 31;
    const int sub = (int) (threadIdx.x >> 5);
    const int nwarps = (int) blockDim.x >> 5;
    const int nrows = n_used * n_ff;
    const int r = (int) blockIdx.x * nwarps + sub;
    if (r >= nrows) {
        return;
    }
    const int s = r / n_ff;
    const int j = r - s * n_ff;
    const int id = ids[s];
    const bool ok = (id >= 0 && id < n_expert);
    if (!ok && lane == 0) {
        *rc = SUPERROC_FP4_ERR_ARG;
    }
    const size_t gbase = ok ? (((size_t) id * (size_t) expert_rows + (size_t) j) * rb_k) : 0;
    const size_t ubase = ok ? (((size_t) id * (size_t) expert_rows + (size_t) n_ff + (size_t) j) * rb_k) : 0;
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k >> 5;
    float eg[1] = {0.f};
    float eu[1] = {0.f};
    float og[1] = {0.f};
    float ou[1] = {0.f};
    ls1_wave_walk2<1>(qtype, gate_up + gbase, gate_up + ubase, true, xq, xd, k, nblk, tsz, lane,
                      eg, eu, og, ou, true);
    const float g = ls1_row_sum(eg[0], og[0], nblk);
    const float u = ls1_row_sum(eu[0], ou[0], nblk);
    if (lane == 0) {
        hs[(size_t) s * (size_t) n_ff + (size_t) j] = superroc_fp4_situ_elem(g, u, beta, lb);
    }
}

// Q2 fold (SUPERROC_INK_QFOLD_MOE=1): this CTA (8 waves) owns 32 consecutive
// rows, four rows per wave run ONE AFTER THE OTHER with exactly the R=1 row
// body above (same qb order, same ls1_row_sum, same registers: the loop is not
// unrolled, so the per-row arithmetic and the occupancy match
// superroc_fp4_k_moe_gate_up_situ_wave). Wave 0 then quantises the block from
// shared memory into the MOE_H slot, and the standalone quant launch is skipped.
__global__ void superroc_fp4_k_moe_gate_up_situ_wave_fold(int qtype, const uint8_t * gate_up, size_t rb_k,
                                    const int * ids,
                                    const int8_t * xq, const float * xd,
                                    float * hs, float beta, float lb,
                                    int n_ff, int expert_rows, int n_used, int n_expert, int k, int * rc,
                                    int8_t * fold_qs, float * fold_ds) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int lane = (int) threadIdx.x & 31;
    const int sub = (int) (threadIdx.x >> 5);
    const int nrows = n_used * n_ff;
    __shared__ float fold_hs[32];
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k >> 5;
#pragma unroll 1
    for (int t = 0; t < 4; ++t) {
        const int r = (int) blockIdx.x * 32 + sub * 4 + t;
        if (r >= nrows) {
            continue;
        }
        const int s = r / n_ff;
        const int j = r - s * n_ff;
        const int id = ids[s];
        const bool ok = (id >= 0 && id < n_expert);
        if (!ok && lane == 0) {
            *rc = SUPERROC_FP4_ERR_ARG;
        }
        const size_t gbase = ok ? (((size_t) id * (size_t) expert_rows + (size_t) j) * rb_k) : 0;
        const size_t ubase = ok ? (((size_t) id * (size_t) expert_rows + (size_t) n_ff + (size_t) j) * rb_k) : 0;
        float eg[1] = {0.f};
        float eu[1] = {0.f};
        float og[1] = {0.f};
        float ou[1] = {0.f};
        ls1_wave_walk2<1>(qtype, gate_up + gbase, gate_up + ubase, true, xq, xd, k, nblk, tsz, lane,
                          eg, eu, og, ou, true);
        const float g = ls1_row_sum(eg[0], og[0], nblk);
        const float u = ls1_row_sum(eu[0], ou[0], nblk);
        if (lane == 0) {
            const float v = superroc_fp4_situ_elem(g, u, beta, lb);
            hs[(size_t) s * (size_t) n_ff + (size_t) j] = v;
            fold_hs[sub * 4 + t] = v;
        }
    }
    // Every wave of the CTA passes through the loop and the barrier; rows
    // beyond nrows are skipped by the guard above, never by an early return.
    __syncthreads();
    if (sub == 0) {
        // Wave 0 quantises the block, one element per lane: lane j holds
        // x[b*32+j]. The max is v at the LOWEST lane attaining the maximum |v|
        // (the serial scan's strict ">" keeps the first maximum); a block whose
        // maximum |v| is zero (all zeros, or NaNs, which the scan never
        // selects) uses max = +0.0f exactly as the scan does.
        const int b = (int) blockIdx.x;
        const unsigned long long mask = ~0ull;
        const float v = fold_hs[lane];
        float m = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(mask, m, off));
        }
        float maxv = 0.f;
        if (m > 0.f) {
            const unsigned long long bits = __ballot_sync(mask, fabsf(v) == m);
            const int jmin = __ffsll((long long) bits) - 1;
            maxv = __shfl_sync(mask, v, jmin);
        }
        const float d = maxv / 127.f;
        const float id = d != 0.f ? 1.0f / d : 0.f;
        if (lane == 0) {
            fold_ds[b] = d;
        }
        fold_qs[(size_t) b * 32 + (size_t) lane] = (int8_t) roundf(v * id);
    }
}

// QFOLD_MOE batch fold: the batch gate outputs over rows of tokens with
// the R=1 wave body (ls1_wave_walk2 + ls1_row_sum, the same qb order and
// reduction the batch kernel's dots reproduce, hence bit-identical hs), one
// CTA (8 waves of 32 lanes) owning 32 consecutive flat outputs, four rows per
// wave run one after the other. Wave 0 then quantises the block from shared
// memory with the serial-block rules, and the standalone h-quant launch is
// skipped. Requires nn % 32 == 0 and n_ff % 32 == 0 (checked by the caller).
__global__ void superroc_fp4_k_moe_gate_up_situ_batch_fold(int qtype, const uint8_t * gate_up, size_t rb_k,
                                    const int * ids,
                                    const int8_t * xq, const float * xd,
                                    float * hs, float beta, float lb,
                                    int n_ff, int expert_rows, int n_used, int n_expert, int k, int * rc,
                                    int8_t * fold_hq, float * fold_hd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int lane = (int) threadIdx.x & 31;
    const int sub = (int) (threadIdx.x >> 5);
    const int per_row = n_used * n_ff;
    __shared__ float fold_hs[32];
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k >> 5;
#pragma unroll 1
    for (int t = 0; t < 4; ++t) {
        const int f = (int) blockIdx.x * 32 + sub * 4 + t;
        const int tt = f / per_row;
        const int rr = f - tt * per_row;
        const int s = rr / n_ff;
        const int j = rr - s * n_ff;
        const int id = ids[(size_t) tt * (size_t) n_used + (size_t) s];
        const bool ok = (id >= 0 && id < n_expert);
        if (!ok && lane == 0) {
            *rc = SUPERROC_FP4_ERR_ARG;
        }
        const size_t gbase = ok ? (((size_t) id * (size_t) expert_rows + (size_t) j) * rb_k) : 0;
        const size_t ubase = ok ? (((size_t) id * (size_t) expert_rows + (size_t) n_ff + (size_t) j) * rb_k) : 0;
        const int8_t * xq_t = xq + (size_t) tt * (size_t) k;
        const float * xd_t = xd + (size_t) tt * (size_t) (k >> 5);
        float eg[1] = {0.f};
        float eu[1] = {0.f};
        float og[1] = {0.f};
        float ou[1] = {0.f};
        ls1_wave_walk2<1>(qtype, gate_up + gbase, gate_up + ubase, true, xq_t, xd_t, k, nblk, tsz, lane,
                          eg, eu, og, ou, true);
        const float g = ls1_row_sum(eg[0], og[0], nblk);
        const float u = ls1_row_sum(eu[0], ou[0], nblk);
        if (lane == 0) {
            const float v = superroc_fp4_situ_elem(g, u, beta, lb);
            hs[(size_t) tt * (size_t) per_row + (size_t) rr] = v;
            fold_hs[sub * 4 + t] = v;
        }
    }
    // Every wave of the CTA passes through the loop and the barrier; the
    // caller guarantees nn % 32 == 0 so every CTA is full.
    __syncthreads();
    if (sub == 0) {
        // Wave 0 quantises the block, one element per lane: lane j holds
        // x[b*32+j]. The max is v at the LOWEST lane attaining the maximum |v|
        // (the serial scan's strict ">" keeps the first maximum); a block whose
        // maximum |v| is zero (all zeros, or NaNs, which the scan never
        // selects) uses max = +0.0f exactly as the scan does.
        const int b = (int) blockIdx.x;
        const unsigned long long mask = ~0ull;
        const float v = fold_hs[lane];
        float m = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(mask, m, off));
        }
        float maxv = 0.f;
        if (m > 0.f) {
            const unsigned long long bits = __ballot_sync(mask, fabsf(v) == m);
            const int jmin = __ffsll((long long) bits) - 1;
            maxv = __shfl_sync(mask, v, jmin);
        }
        const float d = maxv / 127.f;
        const float id = d != 0.f ? 1.0f / d : 0.f;
        if (lane == 0) {
            fold_hd[b] = d;
        }
        fold_hq[(size_t) b * 32 + (size_t) lane] = (int8_t) roundf(v * id);
    }
}

// QFOLD_MOE union fold: the union gate outputs with the same wave body and
// CTA ownership as the batch fold above. The flat output f = pair * n_ff + j
// (pair = row * n_used + slot) reads pair's expert from the device ids and
// pair's row x; hs lands at the union flat index, bit-identical to the union
// gate kernel's (which replays the same per-lane accumulation and row sum).
// Requires npairs * n_ff % 32 == 0 (checked by the caller).
__global__ void superroc_fp4_k_moe_gate_up_situ_union_fold(int qtype, const uint8_t * gate_up, size_t rb_k,
                                    const int * ids,
                                    const int8_t * xq, const float * xd,
                                    float * hs, float beta, float lb,
                                    int n_ff, int expert_rows, int n_used, int n_expert, int k, int npairs, int * rc,
                                    int8_t * fold_hq, float * fold_hd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int lane = (int) threadIdx.x & 31;
    const int sub = (int) (threadIdx.x >> 5);
    __shared__ float fold_hs[32];
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k >> 5;
#pragma unroll 1
    for (int t = 0; t < 4; ++t) {
        const int f = (int) blockIdx.x * 32 + sub * 4 + t;
        const int pair = f / n_ff;
        const int j = f - pair * n_ff;
        const int prow = pair / n_used;
        const int id = ids[pair];
        const bool ok = (id >= 0 && id < n_expert);
        if (!ok && lane == 0) {
            *rc = SUPERROC_FP4_ERR_ARG;
        }
        const size_t gbase = ok ? (((size_t) id * (size_t) expert_rows + (size_t) j) * rb_k) : 0;
        const size_t ubase = ok ? (((size_t) id * (size_t) expert_rows + (size_t) n_ff + (size_t) j) * rb_k) : 0;
        const int8_t * xq_t = xq + (size_t) prow * (size_t) k;
        const float * xd_t = xd + (size_t) prow * (size_t) (k >> 5);
        float eg[1] = {0.f};
        float eu[1] = {0.f};
        float og[1] = {0.f};
        float ou[1] = {0.f};
        ls1_wave_walk2<1>(qtype, gate_up + gbase, gate_up + ubase, true, xq_t, xd_t, k, nblk, tsz, lane,
                          eg, eu, og, ou, true);
        const float g = ls1_row_sum(eg[0], og[0], nblk);
        const float u = ls1_row_sum(eu[0], ou[0], nblk);
        if (lane == 0) {
            const float v = superroc_fp4_situ_elem(g, u, beta, lb);
            hs[(size_t) f] = v;
            fold_hs[sub * 4 + t] = v;
        }
    }
    __syncthreads();
    if (sub == 0) {
        const int b = (int) blockIdx.x;
        const unsigned long long mask = ~0ull;
        const float v = fold_hs[lane];
        float m = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(mask, m, off));
        }
        float maxv = 0.f;
        if (m > 0.f) {
            const unsigned long long bits = __ballot_sync(mask, fabsf(v) == m);
            const int jmin = __ffsll((long long) bits) - 1;
            maxv = __shfl_sync(mask, v, jmin);
        }
        const float d = maxv / 127.f;
        const float id = d != 0.f ? 1.0f / d : 0.f;
        if (lane == 0) {
            fold_hd[b] = d;
        }
        fold_hq[(size_t) b * 32 + (size_t) lane] = (int8_t) roundf(v * id);
    }
}

// Rows-per-wave gate variant. One wave owns R consecutive rows of one slot
// and issues all R rows' block loads of a walk step before the next step, so
// the R rows' loads overlap. Each row keeps EXACTLY the R=1 lane->block
// assignment and ls1_row_sum order, so every output float is bit-identical to
// superroc_fp4_k_moe_gate_up_situ_wave. n_ff is a multiple of 2 and 4 here,
// so an R-aligned group never straddles two slots; the per-row s/j decode
// keeps it correct anyway. Types 100/101 only (the only callers of the wave
// gate); Q8 never reaches this kernel.
template <int R>
__global__ void superroc_fp4_k_moe_gate_up_situ_wave_r(int qtype, const uint8_t * gate_up, size_t rb_k,
                                    const int * ids,
                                    const int8_t * xq, const float * xd,
                                    float * hs, float beta, float lb,
                                    int n_ff, int expert_rows, int n_used, int n_expert, int k, int * rc) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int lane = (int) threadIdx.x & 31;
    const int sub = (int) (threadIdx.x >> 5);
    const int nwarps = (int) blockDim.x >> 5;
    const int nrows = n_used * n_ff;
    const int nwaves = (nrows + R - 1) / R;
    const int stride = (int) gridDim.x * nwarps;
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k >> 5;
    for (int w = (int) blockIdx.x * nwarps + sub; w < nwaves; w += stride) {
        size_t gbase[R];
        size_t ubase[R];
        float eg[R];
        float eu[R];
        float og[R];
        float ou[R];
        float g_red[R];
        float u_red[R];
#pragma unroll
        for (int t = 0; t < R; ++t) {
            const int r = w * R + t;
            const int rr = (r < nrows) ? r : 0;
            const int s = rr / n_ff;
            const int j = rr - s * n_ff;
            const int id = ids[s];
            const bool ok = (r < nrows) && (id >= 0 && id < n_expert);
            if (!ok && lane == 0) {
                *rc = SUPERROC_FP4_ERR_ARG;
            }
            gbase[t] = ok ? (((size_t) id * (size_t) expert_rows + (size_t) j) * rb_k) : 0;
            ubase[t] = ok ? (((size_t) id * (size_t) expert_rows + (size_t) n_ff + (size_t) j) * rb_k) : 0;
            eg[t] = 0.f;
            eu[t] = 0.f;
            og[t] = 0.f;
            ou[t] = 0.f;
        }
        // The R=1 walk below, with the step loop outermost: row t sees step c
        // at qb = lane + 32c into its own even/odd accumulators, the same
        // order ls1_wave_walk2<1> uses, so the per-row sums match exactly.
        const int nsteps = nblk >> 5;
        const int tail = nblk & 31;
        int c = 0;
        for (; c + 1 < nsteps; c += 2) {
#pragma unroll
            for (int t = 0; t < R; ++t) {
                ls1_verify_dot2<1>(qtype, gate_up + gbase[t], gate_up + ubase[t], true, xq, xd, k,
                                   nblk, tsz, lane + (c << 5), &eg[t], &eu[t], true);
            }
#pragma unroll
            for (int t = 0; t < R; ++t) {
                ls1_verify_dot2<1>(qtype, gate_up + gbase[t], gate_up + ubase[t], true, xq, xd, k,
                                   nblk, tsz, lane + ((c + 1) << 5), &og[t], &ou[t], true);
            }
        }
        if (c < nsteps) {
#pragma unroll
            for (int t = 0; t < R; ++t) {
                ls1_verify_dot2<1>(qtype, gate_up + gbase[t], gate_up + ubase[t], true, xq, xd, k,
                                   nblk, tsz, lane + (c << 5), &eg[t], &eu[t], true);
            }
            ++c;
        }
        if (tail != 0 && lane < tail) {
            if ((c & 1) == 0) {
#pragma unroll
                for (int t = 0; t < R; ++t) {
                    ls1_verify_dot2<1>(qtype, gate_up + gbase[t], gate_up + ubase[t], true, xq, xd, k,
                                       nblk, tsz, lane + (c << 5), &eg[t], &eu[t], true);
                }
            } else {
#pragma unroll
                for (int t = 0; t < R; ++t) {
                    ls1_verify_dot2<1>(qtype, gate_up + gbase[t], gate_up + ubase[t], true, xq, xd, k,
                                       nblk, tsz, lane + (c << 5), &og[t], &ou[t], true);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < R; ++t) {
            // The reductions need every lane of the wave active, exactly as
            // in the R=1 kernel: reduce on all lanes, store on lane 0.
            g_red[t] = ls1_row_sum(eg[t], og[t], nblk);
            u_red[t] = ls1_row_sum(eu[t], ou[t], nblk);
        }
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < R; ++t) {
                const int r = w * R + t;
                if (r < nrows) {
                    const int s = r / n_ff;
                    const int j = r - s * n_ff;
                    hs[(size_t) s * (size_t) n_ff + (size_t) j] =
                        superroc_fp4_situ_elem(g_red[t], u_red[t], beta, lb);
                }
            }
        }
    }
}

// Debug check (SUPERROC_INK_QFOLD_MOE_CHECK=1). Launches the R=1 wave kernel into
// a scratch buffer and (a) compares its hs floats with the fold kernel's bit
// for bit, then (b) runs a standalone quant of the fold kernel's hs over the
// MOE_H slot and compares qs/ds with the bytes the fold wrote. One stderr line
// per call; the static counters sum the run.
static void ls1_qfold_moe_verify(int qtype, const uint8_t * gate_up, size_t rb_k,
                                 const int * ids, const int8_t * xq, const float * xd,
                                 float * hs, float beta, float lb,
                                 int n_ff, int expert_rows, int n_used, int n_expert, int k,
                                 int * rc, int8_t * fold_qs, float * fold_ds, size_t nn,
                                 hipStream_t stream) {
    static float * hs_ref = nullptr;
    static size_t hs_ref_cap = 0;
    if (nn > hs_ref_cap) {
        if (hs_ref != nullptr) {
            (void) hipStreamSynchronize(stream);
            (void) hipFree(hs_ref);
            hs_ref = nullptr;
        }
        if (hipMalloc(&hs_ref, nn * sizeof(float)) != hipSuccess) {
            hs_ref = nullptr;
            fprintf(stderr, "INKQFOLD_MOE check n=%zu hs-malloc-failed\n", nn);
            return;
        }
        hs_ref_cap = nn;
    }
    const int nwarps = 8;
    const int nrows = n_used * n_ff;
    superroc_fp4_k_moe_gate_up_situ_wave<<<ls1_gemv_blocks(nrows, nwarps), nwarps * 32, 0, stream>>>(
        qtype, gate_up, rb_k, ids, xq, xd, hs_ref, beta, lb, n_ff, expert_rows, n_used, n_expert, k, rc);
    if (ls1_chk("qfold moe verify r1") != SUPERROC_FP4_OK) {
        return;
    }
    std::vector<float> a(nn);
    std::vector<float> b(nn);
    std::vector<int8_t> fold_q(nn);
    std::vector<float> fold_d(nn / 32);
    if (hipMemcpyAsync(a.data(), hs, nn * sizeof(float), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(b.data(), hs_ref, nn * sizeof(float), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(fold_q.data(), fold_qs, nn, hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(fold_d.data(), fold_ds, (nn / 32) * sizeof(float), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        fprintf(stderr, "INKQFOLD_MOE check n=%zu copy-failed\n", nn);
        return;
    }
    size_t hs_bad = 0;
    for (size_t i = 0; i < nn; ++i) {
        if (memcmp(&a[i], &b[i], sizeof(float)) != 0) ++hs_bad;
    }
    if (superroc_fp4_quant_q8(hs, (int) nn, SUPERROC_FP4_LS1_SLOT_MOE_H, stream) != SUPERROC_FP4_OK) {
        fprintf(stderr, "INKQFOLD_MOE check n=%zu quant-failed\n", nn);
        return;
    }
    std::vector<int8_t> ref_q(nn);
    std::vector<float> ref_d(nn / 32);
    if (hipMemcpyAsync(ref_q.data(), fold_qs, nn, hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(ref_d.data(), fold_ds, (nn / 32) * sizeof(float), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        fprintf(stderr, "INKQFOLD_MOE check n=%zu copy2-failed\n", nn);
        return;
    }
    const int q_eq = memcmp(fold_q.data(), ref_q.data(), nn) == 0 ? 1 : 0;
    const int d_eq = memcmp(fold_d.data(), ref_d.data(), (nn / 32) * sizeof(float)) == 0 ? 1 : 0;
    static size_t calls = 0;
    static size_t bad_calls = 0;
    ++calls;
    if (hs_bad != 0 || !q_eq || !d_eq) ++bad_calls;
    fprintf(stderr, "INKQFOLD_MOE check n=%zu hs_eq=%d hs_bad=%zu qs_eq=%d ds_eq=%d calls=%zu bad_calls=%zu\n",
            nn, hs_bad == 0 ? 1 : 0, hs_bad, q_eq, d_eq, calls, bad_calls);
}

// Experiment: R=2 with explicit scalars (no arrays, no t-loop, no unroll
// pragma). One wave owns rows 2w and 2w+1 of one slot; each step issues row
// a's dots then row b's before the next step. Per-row qb order and
// ls1_row_sum order match the R=1 kernel exactly.
__global__ void superroc_fp4_k_moe_gate_up_situ_wave_r2s(int qtype, const uint8_t * gate_up, size_t rb_k,
                                    const int * ids,
                                    const int8_t * xq, const float * xd,
                                    float * hs, float beta, float lb,
                                    int n_ff, int expert_rows, int n_used, int n_expert, int k, int * rc) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int lane = (int) threadIdx.x & 31;
    const int sub = (int) (threadIdx.x >> 5);
    const int nwarps = (int) blockDim.x >> 5;
    const int nrows = n_used * n_ff;
    const int nwaves = (nrows + 1) / 2;
    const int stride = (int) gridDim.x * nwarps;
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k >> 5;
    for (int w = (int) blockIdx.x * nwarps + sub; w < nwaves; w += stride) {
        const int ra = w * 2;
        const int rb = ra + 1;
        const int rra = (ra < nrows) ? ra : 0;
        const int rrb = (rb < nrows) ? rb : 0;
        const int sa = rra / n_ff;
        const int ja = rra - sa * n_ff;
        const int sb = rrb / n_ff;
        const int jb = rrb - sb * n_ff;
        const int ida = ids[sa];
        const int idb = ids[sb];
        const bool oka = (ra < nrows) && (ida >= 0 && ida < n_expert);
        const bool okb = (rb < nrows) && (idb >= 0 && idb < n_expert);
        if ((!oka || !okb) && lane == 0) {
            *rc = SUPERROC_FP4_ERR_ARG;
        }
        const size_t gbasea = oka ? (((size_t) ida * (size_t) expert_rows + (size_t) ja) * rb_k) : 0;
        const size_t ubasea = oka ? (((size_t) ida * (size_t) expert_rows + (size_t) n_ff + (size_t) ja) * rb_k) : 0;
        const size_t gbaseb = okb ? (((size_t) idb * (size_t) expert_rows + (size_t) jb) * rb_k) : 0;
        const size_t ubaseb = okb ? (((size_t) idb * (size_t) expert_rows + (size_t) n_ff + (size_t) jb) * rb_k) : 0;
        float ega = 0.f;
        float eua = 0.f;
        float oga = 0.f;
        float oua = 0.f;
        float egb = 0.f;
        float eub = 0.f;
        float ogb = 0.f;
        float oub = 0.f;
        const int nsteps = nblk >> 5;
        const int tail = nblk & 31;
        int c = 0;
        for (; c + 1 < nsteps; c += 2) {
            ls1_verify_dot2<1>(qtype, gate_up + gbasea, gate_up + ubasea, true, xq, xd, k,
                               nblk, tsz, lane + (c << 5), &ega, &eua);
            ls1_verify_dot2<1>(qtype, gate_up + gbaseb, gate_up + ubaseb, true, xq, xd, k,
                               nblk, tsz, lane + (c << 5), &egb, &eub);
            ls1_verify_dot2<1>(qtype, gate_up + gbasea, gate_up + ubasea, true, xq, xd, k,
                               nblk, tsz, lane + ((c + 1) << 5), &oga, &oua);
            ls1_verify_dot2<1>(qtype, gate_up + gbaseb, gate_up + ubaseb, true, xq, xd, k,
                               nblk, tsz, lane + ((c + 1) << 5), &ogb, &oub);
        }
        if (c < nsteps) {
            ls1_verify_dot2<1>(qtype, gate_up + gbasea, gate_up + ubasea, true, xq, xd, k,
                               nblk, tsz, lane + (c << 5), &ega, &eua);
            ls1_verify_dot2<1>(qtype, gate_up + gbaseb, gate_up + ubaseb, true, xq, xd, k,
                               nblk, tsz, lane + (c << 5), &egb, &eub);
            ++c;
        }
        if (tail != 0 && lane < tail) {
            if ((c & 1) == 0) {
                ls1_verify_dot2<1>(qtype, gate_up + gbasea, gate_up + ubasea, true, xq, xd, k,
                                   nblk, tsz, lane + (c << 5), &ega, &eua);
                ls1_verify_dot2<1>(qtype, gate_up + gbaseb, gate_up + ubaseb, true, xq, xd, k,
                                   nblk, tsz, lane + (c << 5), &egb, &eub);
            } else {
                ls1_verify_dot2<1>(qtype, gate_up + gbasea, gate_up + ubasea, true, xq, xd, k,
                                   nblk, tsz, lane + (c << 5), &oga, &oua);
                ls1_verify_dot2<1>(qtype, gate_up + gbaseb, gate_up + ubaseb, true, xq, xd, k,
                                   nblk, tsz, lane + (c << 5), &ogb, &oub);
            }
        }
        // Reduce on all lanes (the wavefront reduction needs every lane
        // active), store on lane 0 — the R=1 order.
        const float ga = ls1_row_sum(ega, oga, nblk);
        const float ua = ls1_row_sum(eua, oua, nblk);
        const float gb = ls1_row_sum(egb, ogb, nblk);
        const float ub = ls1_row_sum(eub, oub, nblk);
        if (lane == 0) {
            if (ra < nrows) {
                hs[(size_t) sa * (size_t) n_ff + (size_t) ja] = superroc_fp4_situ_elem(ga, ua, beta, lb);
            }
            if (rb < nrows) {
                hs[(size_t) sb * (size_t) n_ff + (size_t) jb] = superroc_fp4_situ_elem(gb, ub, beta, lb);
            }
        }
    }
}

// Rows per wave (default 1 = today's kernel) and wave width (default 8 =
// today's 256 threads), read once. Anything outside {2, 4} / {4, 8, 16} falls
// back to the default, so an unset or mistyped env is today's path exactly.
static int ls1_situ_wave_rows_per_wave() {
    static int v = -1;
    if (v < 0) {
        v = 1;
        const char * e = ::superroc::core::GetEnv("SUPERROC_FP4_SITU_WAVE_R");
        if (e != nullptr && e[0] != '\0') {
            const int r = atoi(e);
            if (r == 2 || r == 4) v = r;
        }
    }
    return v;
}
static int ls1_situ_wave_nwarps() {
    static int v = -1;
    if (v < 0) {
        v = 8;
        const char * e = ::superroc::core::GetEnv("SUPERROC_FP4_SITU_WAVE_NW");
        if (e != nullptr && e[0] != '\0') {
            const int n = atoi(e);
            if (n == 4 || n == 8 || n == 16) v = n;
        }
    }
    return v;
}

static int ls1_launch_situ_gate(int qtype, const uint8_t * gate_up, size_t rb_k, const int * ids,
                                const int8_t * xq, const float * xd, float * hs, float beta, float lb,
                                int n_ff, int expert_rows, int n_used, int n_expert, int k, int * rc,
                                int8_t * fold_qs, float * fold_ds, int * folded, hipStream_t stream) {
    const int mode = ls1_moe_wave_for(qtype);
    const bool fp4 = (qtype == SUPERROC_FP4_Q4_0_ROCMFP4 || qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST);
    // Mode 3 takes this wave gate on types 100/101 and leaves Q8 on the
    // 64-thread gate below. Mode 1 still sends Q8 through the ilp gate.
    // Unset selects mode 3 only when qtype is 100.
    if ((mode == 1 || mode == 3) && fp4) {
        // Fold the MOE_H q8_1 quant into the wave gate. The fold needs one
        // CTA to own 32 consecutive rows. MEASURED alternatives are worse in
        // this decode: R=4 x 8 waves 39.98 tok/s and 16 waves x R=2 41.99 vs
        // R=1 43.49 (-n 32 -d 2048), because both run 4x fewer waves. The fold
        // kernel keeps 8-wave CTAs and gives each wave four rows one after the
        // other (the R=1 body, not unrolled), so occupancy and per-row
        // arithmetic match the fast kernel; grid = nrows/32. Only then is the
        // fold launched and *folded set to 1; otherwise fall back exactly.
        if (fold_qs != nullptr && fold_ds != nullptr) {
            const int nrows_f = n_used * n_ff;
            const int rows_per_cta = 32;
            const int grid_f = ls1_gemv_blocks(nrows_f, rows_per_cta);
            if ((nrows_f % rows_per_cta) == 0 && (n_ff % 32) == 0 &&
                (long) grid_f * rows_per_cta == (long) nrows_f) {
                if (folded != nullptr) *folded = 1;
                superroc_fp4_k_moe_gate_up_situ_wave_fold<<<(unsigned) grid_f, 256, 0, stream>>>(
                    qtype, gate_up, rb_k, ids, xq, xd, hs, beta, lb, n_ff, expert_rows, n_used, n_expert, k, rc,
                    fold_qs, fold_ds);
                return ls1_chk("moe gate/up wave fold");
            }
            static bool warned = false;
            if (!warned) {
                warned = true;
                fprintf(stderr, "INKQFOLD_MOE fallback nrows=%d n_ff=%d grid=%d: quant stays separate\n",
                        nrows_f, n_ff, grid_f);
            }
        }
        // R rows per wave (default 1) and nwarps (default 8). R=1 keeps
        // today's kernel; R=2/4 use the interleaved variant (bit-identical).
        const int vr = ls1_situ_wave_rows_per_wave();
        const int nwarps = ls1_situ_wave_nwarps();
        const int nrows = n_used * n_ff;
        if (vr == 2) {
            const int nwaves = (nrows + 1) / 2;
            superroc_fp4_k_moe_gate_up_situ_wave_r2s<<<(unsigned) ls1_gemv_blocks(nwaves, nwarps), nwarps * 32, 0, stream>>>(
                qtype, gate_up, rb_k, ids, xq, xd, hs, beta, lb, n_ff, expert_rows, n_used, n_expert, k, rc);
            return ls1_chk("moe gate/up wave r2s");
        }
        if (vr == 4) {
            const int nwaves = (nrows + 3) / 4;
            superroc_fp4_k_moe_gate_up_situ_wave_r<4><<<(unsigned) ls1_gemv_blocks(nwaves, nwarps), nwarps * 32, 0, stream>>>(
                qtype, gate_up, rb_k, ids, xq, xd, hs, beta, lb, n_ff, expert_rows, n_used, n_expert, k, rc);
            return ls1_chk("moe gate/up wave r4");
        }
        superroc_fp4_k_moe_gate_up_situ_wave<<<(unsigned) ls1_gemv_blocks(nrows, nwarps), nwarps * 32, 0, stream>>>(
            qtype, gate_up, rb_k, ids, xq, xd, hs, beta, lb, n_ff, expert_rows, n_used, n_expert, k, rc);
        return ls1_chk("moe gate/up wave");
    }
    if (mode == 1 || mode == 2) {
        superroc_fp4_k_moe_gate_up_situ_ilp<<<(unsigned) n_ff * (unsigned) n_used, 64, 0, stream>>>(
            qtype, gate_up, rb_k, ids, xq, xd, hs, beta, lb, n_ff, expert_rows, n_expert, k, rc);
        return ls1_chk("moe gate/up ilp");
    }
    superroc_fp4_k_moe_gate_up_situ<<<(unsigned) n_ff * (unsigned) n_used, 64, 0, stream>>>(
        qtype, gate_up, rb_k, ids, xq, xd, hs, beta, lb, n_ff, expert_rows, n_expert, k, rc);
    return ls1_chk("moe gate/up");
}

extern "C" void superroc_fp4_expert_split_arm(int on) {
    g_moe_split.arm = on ? 1 : 0;
    if (on) moe_split_ensure();
}

extern "C" void superroc_fp4_expert_split_flush(void) {
    const int used = g_moe_split.used;
    const int trunc = g_moe_split.trunc;
    const int mode = ls1_moe_wave_override();
    g_moe_split.used = 0;
    g_moe_split.trunc = 0;
    g_moe_split.arm = 0;
    if (!moe_split_wanted() || used < 5) return;
    const int groups = used / 5;
    double us[4] = {0.0, 0.0, 0.0, 0.0};
    for (int g = 0; g < groups; ++g) {
        for (int k = 0; k < 4; ++k) {
            float ms = 0.f;
            hipEvent_t a = g_moe_split.pool[g * 5 + k];
            hipEvent_t b = g_moe_split.pool[g * 5 + k + 1];
            if (a == nullptr || b == nullptr) continue;
            if (hipEventElapsedTime(&ms, a, b) != hipSuccess) continue;
            us[k] += (double) ms * 1000.0;
        }
    }
    fprintf(stderr,
            "INK_EXPERT_SPLIT mode=%d quant_x n=%d us=%.1f gate n=%d us=%.1f quant_h n=%d us=%.1f down n=%d us=%.1f trunc=%d\n",
            mode, groups, us[0], groups, us[1], groups, us[2], groups, us[3], trunc);
}

// ---------------------------------------------------------------------------
// The small-m decode forward, for MTP verification.
//
// A speculative verify runs m = 2..4 rows of the SAME weights against m different
// activations. The m = 1 path reads every weight byte once per row, so m rows cost m times
// the bandwidth. This form reads each weight row ONCE and spends the extra work on m sets
// of dot products: the four v_perm of the codebook and the four 32-bit loads of the block
// are done once per 32 weights and reused for every column. That is llama.cpp's
// `mul_mat_vec_q` with ncols_dst <= 8, which is the model the fork uses too.
//
//   superroc_fp4_k_gemv_verify_mt  -- one wave per pair of rows, m columns each, y is [m][n] token-major
//   superroc_fp4_k_moe_gu_m        -- the grouped expert FFN's gate+up+SwiGLU over (token x slot) pairs
//   superroc_fp4_k_moe_down_m      -- its down + weighted sum, m accumulators in one register set
//
// Both grouped kernels take the per-pair expert id from DEVICE memory and never sync, like
// their m = 1 counterparts. Nothing here is wired into Step; the multi-row verify calls it.
enum { SUPERROC_FP4_LS1_MAX_M = 8 };
// One wave per eight rows and at most eight waves in a group.
enum { SUPERROC_FP4_TILES_MAX_M = 64 };

// gate + up + SwiGLU for every (token, slot) pair. ids_d and weights_d are indexed by the
// flat slot s = token * n_used + slot, and are DEVICE pointers.
__global__ void superroc_fp4_k_moe_gu_m(int qtype, const uint8_t * gate, const uint8_t * up, size_t rb_k,
                           const int8_t * xq, const float * xd,
                           const int * ids_d, float * hs, float limit,
                           int n_used, int n_expert, int k, int n_ff, int n_slots,
                           int * rc, int group) {
    const int r = (int) blockIdx.x;
    const int s = r / n_ff;                  // flat (token, slot)
    const int j = r - s * n_ff;              // output row inside that expert
    const int t = s / n_used;                // which token
    __shared__ float red[32];

    const int id = ids_d[s];
    if (id == SUPERROC_FP4_NO_EXPERT) return;
    const bool ok = (id >= 0 && id < n_expert);
    if (!ok && threadIdx.x == 0) {
        *rc = SUPERROC_FP4_ERR_ARG;
    }
    const int tsz = superroc_fp4_type_size(qtype);
    const size_t base = ok ? ls1_grouped_row(id, n_ff, j, rb_k, tsz, group) : 0;
    const int8_t * xqt = xq + (size_t) t * (size_t) k;
    const float * xdt = xd + (size_t) t * (size_t) (k / 32);

    const float g = ls1_block_sum(ls1_dot_row_q8_stride(qtype, gate + base, xqt, xdt, k, tsz * group), red);
    const float u = ls1_block_sum(ls1_dot_row_q8_stride(qtype, up + base, xqt, xdt, k, tsz * group), red);
    if (threadIdx.x == 0) {
        hs[(size_t) s * (size_t) n_ff + (size_t) j] = superroc_fp4_swiglu_elem(g, u, limit);
    }
}

// down + the weighted sum over slots, one wave per pair of output rows. The slots stay in flat
// (token, slot) order and each token's sum is its own, so the order per token is fixed: the same
// determinism the m = 1 kernel has. hs[s] belongs to ONE token, s / n_used: adding its dot to all
// m sums was the first version of this kernel and every element came out wrong. A narrow n_ff
// leaves most of a 64-thread group idle (n_ff = 640 is 20 blocks), and each slot of each row
// reduced through two barriers, so this kernel ran at half the memory's rate; the two rows of a
// pair share their activation load and need neither.
__global__ void superroc_fp4_k_moe_down_m(int qtype, const uint8_t * down, size_t rb_ff,
                             const int * ids_d, const float * weights_d,
                             const int8_t * hq, const float * hd,
                             float * y, int n_used, int n_expert, int k, int n_ff,
                             int m, int * rc, int group) {
    const int lane = (int) threadIdx.x;
    const int tsz = superroc_fp4_type_size(qtype);
    const int nb = n_ff >> 5;
    const int npair = (k + 1) >> 1;
    for (int pair = (int) blockIdx.x; pair < npair; pair += (int) gridDim.x) {
        const int j0 = pair << 1;
        const int j1 = j0 + 1;
        const bool has1 = j1 < k;
        int s = 0;
        for (int t = 0; t < m; ++t) {
            float a0 = 0.f;
            float a1 = 0.f;
            for (int slot = 0; slot < n_used; ++slot, ++s) {
                const int id = ids_d[s];
                if (id == SUPERROC_FP4_NO_EXPERT) continue;
                const bool ok = (id >= 0 && id < n_expert);
                if (!ok && lane == 0) {
                    *rc = SUPERROC_FP4_ERR_ARG;
                }
                const size_t base0 = ok ? ls1_grouped_row(id, k, j0, rb_ff, tsz, group) : 0;
                const size_t base1 = (has1 && ok) ? ls1_grouped_row(id, k, j1, rb_ff, tsz, group) : base0;
                float e0[1] = {0.f};
                float e1[1] = {0.f};
                float o0[1] = {0.f};
                float o1[1] = {0.f};
                ls1_wave_walk2<1>(qtype, down + base0, down + base1, has1,
                                  hq + (size_t) s * (size_t) n_ff, hd + (size_t) s * (size_t) nb,
                                  n_ff, nb, tsz * group, lane, e0, e1, o0, o1, true);
                const float p0 = ls1_row_sum(e0[0], o0[0], nb);
                const float p1 = has1 ? ls1_row_sum(e1[0], o1[0], nb) : 0.f;
                if (lane == 0) {
                    a0 += weights_d[s] * p0;
                    a1 += weights_d[s] * p1;
                }
            }
            if (lane == 0) {
                y[(size_t) t * (size_t) k + (size_t) j0] = a0;
                if (has1) {
                    y[(size_t) t * (size_t) k + (size_t) j1] = a1;
                }
            }
        }
    }
}

// One expert, m rows. Each gate/up/down row is decoded once and dotted
// against every token. The per-thread block order, ls1_block_sum, SwiGLU and
// `acc += weight * part` match superroc_fp4_k_moe_gu_m / superroc_fp4_k_moe_down_m at n_used = 1.
__global__ void superroc_fp4_k_moe_gu_one_m(int qtype, const uint8_t * gate, const uint8_t * up,
                               size_t rb_k, const int8_t * xq, const float * xd,
                               const int * ids_d, float * hs, float limit,
                               int n_expert, int k, int n_ff, int m, int * rc) {
    const int j = (int) blockIdx.x;
    __shared__ float red[32];
    const int id = ids_d[0];
    bool ok = (id >= 0 && id < n_expert);
    for (int t = 1; t < m; ++t) {
        if (ids_d[t] != id) ok = false;
    }
    if (!ok && threadIdx.x == 0) {
        *rc = SUPERROC_FP4_ERR_ARG;
    }
    const size_t base = ok ? (((size_t) id * (size_t) n_ff + (size_t) j) * rb_k) : 0;
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k / 32;
    const int nb32 = k / 32;
    const uint8_t * grow = gate + base;
    const uint8_t * urow = up + base;
    float sg[SUPERROC_FP4_LS1_MAX_M], su[SUPERROC_FP4_LS1_MAX_M];
    for (int t = 0; t < SUPERROC_FP4_LS1_MAX_M; ++t) {
        sg[t] = 0.f;
        su[t] = 0.f;
    }
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        const ls1_blk32 cg = ls1_load_blk32(qtype, grow + (size_t) qb * (size_t) tsz);
        const ls1_blk32 cu = ls1_load_blk32(qtype, urow + (size_t) qb * (size_t) tsz);
        for (int t = 0; t < m; ++t) {
            const int8_t * xqt = xq + (size_t) t * (size_t) k + (size_t) qb * 32;
            const float xdt = xd[(size_t) t * (size_t) nb32 + (size_t) qb];
            sg[t] += ls1_dot_blk32(cg, xqt, xdt);
            su[t] += ls1_dot_blk32(cu, xqt, xdt);
        }
    }
    for (int t = 0; t < m; ++t) {
        const float g = ls1_block_sum(sg[t], red);
        const float u = ls1_block_sum(su[t], red);
        if (threadIdx.x == 0) {
            hs[(size_t) t * (size_t) n_ff + (size_t) j] = superroc_fp4_swiglu_elem(g, u, limit);
        }
    }
}

__global__ void superroc_fp4_k_moe_down_one_m(int qtype, const uint8_t * down, size_t rb_ff,
                                 const int * ids_d, const float * weights_d,
                                 const int8_t * hq, const float * hd, float * y,
                                 int n_expert, int k, int n_ff, int m, int * rc) {
    const int j = (int) blockIdx.x;
    __shared__ float red[32];
    const int id = ids_d[0];
    bool ok = (id >= 0 && id < n_expert);
    for (int t = 1; t < m; ++t) {
        if (ids_d[t] != id) ok = false;
    }
    if (!ok && threadIdx.x == 0) {
        *rc = SUPERROC_FP4_ERR_ARG;
    }
    const size_t base = ok ? (((size_t) id * (size_t) k + (size_t) j) * rb_ff) : 0;
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = n_ff / 32;
    const uint8_t * drow = down + base;
    float part[SUPERROC_FP4_LS1_MAX_M];
    float acc[SUPERROC_FP4_LS1_MAX_M];
    for (int t = 0; t < SUPERROC_FP4_LS1_MAX_M; ++t) {
        part[t] = 0.f;
        acc[t] = 0.f;
    }
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        const ls1_blk32 c = ls1_load_blk32(qtype, drow + (size_t) qb * (size_t) tsz);
        for (int t = 0; t < m; ++t) {
            part[t] += ls1_dot_blk32(
                c, hq + (size_t) t * (size_t) n_ff + (size_t) qb * 32,
                hd[(size_t) t * (size_t) (n_ff / 32) + (size_t) qb]);
        }
    }
    for (int t = 0; t < m; ++t) {
        // n_used == 1, so slot s is the token and this is the only term.
        const float p = ls1_block_sum(part[t], red);
        if (threadIdx.x == 0) {
            acc[t] += weights_d[t] * p;
        }
    }
    if (threadIdx.x == 0) {
        for (int t = 0; t < m; ++t) {
            y[(size_t) t * (size_t) k + (size_t) j] = acc[t];
        }
    }
}

// The small-m pair and hs live in the slot sets (one per stream).
// Quantise n_tokens * k floats (token-major) into the calling stream's set,
// handing the pair back.
static int ls1_quant_m(const float * x, int total, hipStream_t stream,
                       int8_t ** qs, float ** ds) {
    if (x == nullptr || total <= 0 || (total % 32) != 0) return SUPERROC_FP4_ERR_ARG;
    const int set = superroc_fp4_slots_for_stream_at(stream, __func__, (long) total, false);
    if (set < 0) return set;  // Refused: the caller declines, never waits.
    const int rc = superroc_fp4_slots_grow_q8m(set, total, stream, qs, ds);
    if (rc != SUPERROC_FP4_OK) return rc;
    const int nb = total / 32;
    const int threads = 256;
    superroc_fp4_k_q8_1_quant<<<(nb + threads - 1) / threads, threads, 0, stream>>>(x, *qs, *ds, nb);
    return ls1_chk("q8 quant m");
}

// Matvec of n rows against m activation columns, activations already in Q8_1.
// y is [m][n] token-major: y[t * n + row].
extern "C" int superroc_fp4_gemv_q8_m(int qtype, const void * W, const int8_t * xq, const float * xd,
                               float * y, int k, int n, int m, hipStream_t stream) {
    size_t rb = superroc_fp4_row_bytes(qtype, k);
    if (!W || !xq || !xd || !y || rb == 0 || n <= 0) return SUPERROC_FP4_ERR_ARG;
    if (m < 1 || m > SUPERROC_FP4_LS1_MAX_M || (k % 32) != 0) return SUPERROC_FP4_ERR_ARG;
    if (qtype != SUPERROC_FP4_Q4_0_ROCMFP4 && qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST) return SUPERROC_FP4_ERR_ARG;
    const int launched = ls1_launch_rows_q8(qtype, (const uint8_t *) W, rb, xq, xd, y, k, n, m, stream);
    if (launched != SUPERROC_FP4_OK) return launched;
    return ls1_chk("gemv q8 m");
}

// Quantise-only entry. See the header for the sharing rule.
extern "C" int superroc_fp4_quant_m(const float * x, int n_tokens, int k, hipStream_t stream,
                             const int8_t ** xq, const float ** xd) {
    if (xq == nullptr || xd == nullptr) return SUPERROC_FP4_ERR_ARG;
    if (n_tokens < 1 || n_tokens > SUPERROC_FP4_LS1_MAX_M || k <= 0 || (k % 32) != 0) return SUPERROC_FP4_ERR_ARG;
    int8_t * qs = nullptr;
    float * ds = nullptr;
    const int rc = ls1_quant_m(x, n_tokens * k, stream, &qs, &ds);
    if (rc != SUPERROC_FP4_OK) return rc;
    *xq = qs;
    *xd = ds;
    return SUPERROC_FP4_OK;
}

// Same, but quantising m * k floats from float first.
extern "C" int superroc_fp4_gemv_m(int qtype, const void * W, const float * x, float * y,
                            int k, int n, int m, hipStream_t stream) {
    int8_t * qs = nullptr;
    float * ds = nullptr;
    const int rc = ls1_quant_m(x, m * k, stream, &qs, &ds);
    if (rc != SUPERROC_FP4_OK) return rc;
    return superroc_fp4_gemv_q8_m(qtype, W, qs, ds, y, k, n, m, stream);
}

// Grouped expert FFN over n_tokens * n_used (token, slot) pairs, for one token batch.
// ids_d / weights_d are DEVICE pointers, flat and indexed s = token * n_used + slot.
// y is [n_tokens][k] token-major. No sync, no host round trip.
// Read each routed expert once per verify round: rows of a round share experts, so from four rows
// up this reads fewer weights than a slot-by-slot walk. One wave per record and pair of rows, no
// barrier in the walk. A record is id | cnt << 16 | f0 << 24 | f1 << 32 | f2 << 40 | f3 << 48 with
// f = row * n_used + slot; a fifth occurrence opens another record. rec[0] holds the count.
// Every value equals superroc_fp4_k_moe_gu_m and superroc_fp4_k_moe_down_m.
enum { SUPERROC_FP4_ONCE_MAX_SLOTS = 120, SUPERROC_FP4_ONCE_MAX_EXPERTS = 1024 };

// One record per distinct routed expert, first-seen order; s_open maps an expert to its record with room.
__global__ void superroc_fp4_k_moe_group_once(const int * ids, int n_slots, int n_expert, unsigned long long * rec, int * rc) {
    __shared__ int s_ids[SUPERROC_FP4_ONCE_MAX_SLOTS];
    __shared__ short s_open[SUPERROC_FP4_ONCE_MAX_EXPERTS];
    __shared__ unsigned long long s_rec[SUPERROC_FP4_ONCE_MAX_SLOTS + 1];
    const int tid = (int) threadIdx.x;
    if (tid < n_slots) {
        s_ids[tid] = ids[tid];
    }
    for (int i = tid; i < n_expert; i += 128) {
        s_open[i] = -1;
    }
    __syncthreads();
    if (tid == 0) {
        int n = 0;
        for (int f = 0; f < n_slots; ++f) {
            int id = s_ids[f];
            if (id == SUPERROC_FP4_NO_EXPERT) continue;
            if (id < 0 || id >= n_expert) {
                *rc = SUPERROC_FP4_ERR_ARG;
                id = 0;
            }
            int g = s_open[id];
            if (g < 0) {
                g = n++;
                s_rec[g + 1] = (unsigned long long) id;
                s_open[id] = (short) g;
            }
            const unsigned long long r = s_rec[g + 1];
            const int c = (int) ((r >> 16) & 0xffULL);
            s_rec[g + 1] = (r & ~(0xffULL << 16)) | ((unsigned long long) (c + 1) << 16) |
                           ((unsigned long long) f << (24 + 8 * c));
            if (c == 3) {
                s_open[id] = -1;
            }
        }
        s_rec[0] = (unsigned long long) n;
    }
    __syncthreads();
    if (tid <= SUPERROC_FP4_ONCE_MAX_SLOTS) {
        rec[tid] = s_rec[tid];
    }
}

// Flash Next, 4..8 tokens with up to 64 expert slots in all. Each wave
// constructs bit planes for its 32 IDs. A second wave exchanges planes
// so matches crossing slot 31/32 stay in the same group. A leader every
// four occurrences reproduces the serial cap, including invalid IDs
// remapped to zero. The leader prefix restores first-open record order.
template<int Waves>
__global__ void __launch_bounds__(32 * Waves)
fn_plan33(const int* ids, int slots, int experts, unsigned long long* rec, int* rc) {
    static_assert(Waves == 1 || Waves == 2);
    __shared__ unsigned planes[2][11];
    __shared__ unsigned errors[2], starts[2];
    const unsigned tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
    // A slot without an expert joins no group. The others compare their ids
    // among themselves only.
    const bool mine_in = tid < static_cast<unsigned>(slots);
    const int raw = mine_in ? ids[tid] : 0;
    const bool live = mine_in && raw != SUPERROC_FP4_NO_EXPERT;
    const bool bad = live && (raw < 0 || raw >= experts);
    const unsigned id = !live || bad ? 0u : static_cast<unsigned>(raw);
    unsigned invalid = static_cast<unsigned>(__ballot(bad));
    const unsigned lives = static_cast<unsigned>(__ballot(live));
    unsigned local = lives;
    unsigned mine = 0;
#pragma unroll
    for (unsigned b = 0; b < 10; ++b) {
        const bool bit = (id & (1u << b)) != 0;
        const unsigned ones = static_cast<unsigned>(__ballot(bit));
        local &= bit ? ones : ~ones;
        if (lane == b) mine = ones;
    }
    using Mask = unsigned long long;
    Mask same = local;
    if constexpr (Waves == 2) {
        if (lane == 10) mine = lives;
        if (lane <= 10) planes[wave][lane] = mine;
        if (lane == 0) errors[wave] = invalid;
        __syncthreads();
        unsigned peer = planes[wave ^ 1u][10];
#pragma unroll
        for (unsigned b = 0; b < 10; ++b) {
            const unsigned ones = planes[wave ^ 1u][b];
            peer &= (id & (1u << b)) ? ones : ~ones;
        }
        same = wave ? (Mask(local) << 32) | peer : (Mask(peer) << 32) | local;
        invalid |= errors[wave ^ 1u];
    }
    same &= ~0ull >> (64 - slots);  // 64 slots fill the mask
    const Mask lower = (1ull << tid) - 1ull;
    const bool owner = live && ((__builtin_popcountll(same & lower) & 3) == 0);
    const unsigned leaders = static_cast<unsigned>(__ballot(owner));
    unsigned index = __builtin_popcount(leaders & ((1u << lane) - 1u));
    unsigned count = __builtin_popcount(leaders);
    if constexpr (Waves == 2) {
        if (lane == 0) starts[wave] = count;
        __syncthreads();
        if (wave) index += starts[0];
        else count += starts[1];
    }
    if (tid == 0) {
        rec[0] = count;
        if (invalid) *rc = SUPERROC_FP4_ERR_ARG;
    }
    if (!owner) return;
    Mask rest = same & ~lower;
    const int remaining = __builtin_popcountll(rest);
    const int fans = remaining < 4 ? remaining : 4;
    Mask packed = id | (Mask(fans) << 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (rest) {
            packed |= Mask(__builtin_ctzll(rest)) << (24 + i * 8);
            rest &= rest - 1ull;
        }
    }
    rec[index + 1] = packed;
}

static void launch_plan33(const int* ids, int slots, int experts,
                          unsigned long long* rec, int* rc, hipStream_t stream) {
    if (slots <= 32)
        fn_plan33<1><<<1, 32, 0, stream>>>(ids, slots, experts, rec, rc);
    else
        fn_plan33<2><<<1, 64, 0, stream>>>(ids, slots, experts, rec, rc);
}

// Test entry point. Both planners consume the same device ID buffer.
// Only the count and occupied records belong to the output contract.
extern "C" int superroc_fp4_plan33_compare(const int* ids, int slots, int experts,
        unsigned long long* serial, unsigned long long* parallel, int* errors, hipStream_t stream) {
    if (!ids || !serial || !parallel || !errors || slots < 28 || slots > 56 ||
        slots % 7 || experts < 1 || experts > 1024) return SUPERROC_FP4_ERR_ARG;
    superroc_fp4_k_moe_group_once<<<1, 128, 0, stream>>>(ids, slots, experts, serial, errors);
    launch_plan33(ids, slots, experts, parallel, errors + 1, stream);
    return ls1_chk("plan33 record check");
}

__device__ __forceinline__ void ls1_once_rec(const unsigned long long * p, unsigned & lo, unsigned & hi) {
    const unsigned long long r = *p;
    lo = __builtin_amdgcn_readfirstlane((unsigned) r);
    hi = __builtin_amdgcn_readfirstlane((unsigned) (r >> 32));
}

__device__ __forceinline__ void ls1_once_fans(unsigned lo, unsigned hi, int * f) {
    f[0] = (int) (lo >> 24);
    f[1] = (int) (hi & 0xffu);
    f[2] = (int) ((hi >> 8) & 0xffu);
    f[3] = (int) ((hi >> 16) & 0xffu);
}

template<bool Int35>
__device__ __forceinline__ float ls1_once_dot(const ls1_blk32 & c, const int * q8, float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        sumi0 = (int) __builtin_amdgcn_sudot4(true, c.vx[l], true, q8[l + 0], sumi0, false);
        sumi1 = (int) __builtin_amdgcn_sudot4(true, c.vy[l], true, q8[l + 4], sumi1, false);
    }
    if constexpr (Int35) return xd * superroc_fp4_scaled35(c.slo, sumi0, sumi1);
    return xd * (c.slo * (float) sumi0 + c.shi * (float) sumi1);
}

template <int F, bool Int35 = false>
__device__ __forceinline__ void ls1_once_gu_step(int qtype, const uint8_t * g0, const uint8_t * u0, const uint8_t * g1,
                                           const uint8_t * u1, const int8_t * xq, const float * xd, int k,
                                           int nblk, int tsz, int qb, const int * t, float * sg0, float * su0,
                                           float * sg1, float * su1) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const size_t bo = (size_t) qb * (size_t) tsz;
    const ls1_blk32 cg0 = ls1_load_blk32(qtype, g0 + bo);
    const ls1_blk32 cu0 = ls1_load_blk32(qtype, u0 + bo);
    const ls1_blk32 cg1 = ls1_load_blk32(qtype, g1 + bo);
    const ls1_blk32 cu1 = ls1_load_blk32(qtype, u1 + bo);
#pragma unroll
    for (int m = 0; m < F; ++m) {
        const int * q8 = (const int *) (xq + (size_t) t[m] * (size_t) k + (size_t) qb * 32);
        int q[8];
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            q[l] = q8[l];
        }
        const float d = xd[(size_t) t[m] * (size_t) nblk + (size_t) qb];
        sg0[m] += ls1_once_dot<Int35>(cg0, q, d);
        su0[m] += ls1_once_dot<Int35>(cu0, q, d);
        sg1[m] += ls1_once_dot<Int35>(cg1, q, d);
        su1[m] += ls1_once_dot<Int35>(cu1, q, d);
    }
}

// Blocks 64..79 of a FAST pair used to issue four half-wave decodes.
// The low half now computes both matrices for the even row and the high
// half does so for the odd row. No change to the two full 32-block passes.
template<int F, bool Int35>
__device__ __forceinline__ void fn_gu_tail35(
        const uint8_t* g0, const uint8_t* u0, const int8_t* xq, const float* xd,
        int lane, const int* t, float* eg0, float* eu0, float* eg1, float* eu1) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr int type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
    const int qb = 64 + (lane & 15);
    const int offset = qb * 34 + (lane >> 4) * 17;
    const ls1_blk32 cg = ls1_load_blk32(type, g0 + offset);
    const ls1_blk32 cu = ls1_load_blk32(type, u0 + offset);
#pragma unroll
    for (int m = 0; m < F; ++m) {
        const int block = t[m] * 80 + qb;
        const auto* q = reinterpret_cast<const int*>(xq + block * 32);
        const float d = xd[block];
        const float g = ls1_once_dot<Int35>(cg, q, d);
        const float u = ls1_once_dot<Int35>(cu, q, d);
        float g1 = __uint_as_float(__builtin_amdgcn_permlanex16(
            0u, __float_as_uint(g), 0x76543210u, 0xfedcba98u, false, false));
        float u1 = __uint_as_float(__builtin_amdgcn_permlanex16(
            0u, __float_as_uint(u), 0x76543210u, 0xfedcba98u, false, false));
        // Keep both exchanges before the predicate with all 32 lanes live.
        asm volatile("" : "+v"(g1), "+v"(u1));
        if (lane < 16) {
            eg0[m] += g;
            eu0[m] += u;
            eg1[m] += g1;
            eu1[m] += u1;
        }
    }
}

template <int F, bool Local32 = false, bool Tail35 = false, bool Int35 = false>
__device__ __forceinline__ void ls1_once_gu_body(int qtype, const uint8_t * gate, const uint8_t * up, size_t rb_k, int id,
                                           const int8_t * xq, const float * xd, float * hs, float limit, int n_used,
                                           int recip, int n_ff, int k, int j0, const int * f, int lane, int group) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k >> 5;
    const int nsteps = nblk >> 5;
    const int tail = nblk & 31;
    const int stride = tsz * group;
    const size_t base0 = ls1_grouped_row(id, n_ff, j0, rb_k, tsz, group);
    const size_t base1 = ls1_grouped_row(id, n_ff, j0 + 1, rb_k, tsz, group);
    const uint8_t * g0 = gate + base0;
    const uint8_t * u0 = up + base0;
    const uint8_t * g1 = gate + base1;
    const uint8_t * u1 = up + base1;
    int t[F];
#pragma unroll
    for (int m = 0; m < F; ++m) {
        t[m] = (f[m] * recip) >> 16;
    }
    float eg0[F], eu0[F], eg1[F], eu1[F], og0[F], ou0[F], og1[F], ou1[F];
#pragma unroll
    for (int m = 0; m < F; ++m) {
        eg0[m] = eu0[m] = eg1[m] = eu1[m] = og0[m] = ou0[m] = og1[m] = ou1[m] = 0.f;
    }
    int c = 0;
    for (; c + 1 < nsteps; c += 2) {
        ls1_once_gu_step<F, Int35>(qtype, g0, u0, g1, u1, xq, xd, k, nblk, stride, lane + (c << 5), t, eg0, eu0, eg1, eu1);
        ls1_once_gu_step<F, Int35>(qtype, g0, u0, g1, u1, xq, xd, k, nblk, stride, lane + ((c + 1) << 5), t, og0, ou0, og1, ou1);
    }
    if (c < nsteps) {
        ls1_once_gu_step<F, Int35>(qtype, g0, u0, g1, u1, xq, xd, k, nblk, stride, lane + (c << 5), t, eg0, eu0, eg1, eu1);
        ++c;
    }
    if constexpr (Tail35) {
        fn_gu_tail35<F, Int35>(g0, u0, xq, xd, lane, t, eg0, eu0, eg1, eu1);
    } else if (tail != 0 && lane < tail) {
        if ((c & 1) == 0) {
            ls1_once_gu_step<F, Int35>(qtype, g0, u0, g1, u1, xq, xd, k, nblk, stride, lane + (c << 5), t, eg0, eu0, eg1, eu1);
        } else {
            ls1_once_gu_step<F, Int35>(qtype, g0, u0, g1, u1, xq, xd, k, nblk, stride, lane + (c << 5), t, og0, ou0, og1, ou1);
        }
    }
#pragma unroll
    for (int m = 0; m < F; ++m) {
        const float rg0 = ls1_row_sum(eg0[m], og0[m], nblk);
        const float ru0 = ls1_row_sum(eu0[m], ou0[m], nblk);
        const float rg1 = ls1_row_sum(eg1[m], og1[m], nblk);
        const float ru1 = ls1_row_sum(eu1[m], ou1[m], nblk);
        if (lane == 0) {
            const size_t out = Local32 ? (size_t) (m * 32 + (j0 & 31))
                                       : (size_t) f[m] * (size_t) n_ff + (size_t) j0;
            hs[out] = superroc_fp4_swiglu_elem(rg0, ru0, limit);
            hs[out + 1] = superroc_fp4_swiglu_elem(rg1, ru1, limit);
        }
    }
}

// Flash Next grouped gate/up and hidden quantization in one launch.
// A workgroup owns a full 32-value block for all fans of one routing
// record. Reuse the existing wave arithmetic. Preserve the float scratch
// for diagnostics, with coalesced writes in the packing waves.
__global__ void __launch_bounds__(512)
fn_gu_quant32(const uint8_t* gate, const uint8_t* up, const unsigned long long* recs,
              const int8_t* xq, const float* xd, float* hs, float limit,
              int8_t* hq, float* hd) {
    constexpr int type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
    constexpr int k = 2560, ff = 640, used = 7, rb = 1360, group = 2;
    constexpr int recip = (65536 + used - 1) / used;
    __shared__ float tile[4 * 32];
    unsigned lo, hi;
    ls1_once_rec(recs, lo, hi);
    const int g = static_cast<int>(blockIdx.y);
    if (g >= static_cast<int>(lo)) return;  // uniform over the entire workgroup
    ls1_once_rec(recs + g + 1, lo, hi);
    const int id = static_cast<int>(lo & 0xffffu);
    const int count = static_cast<int>((lo >> 16) & 0xffu);
    int f[4];
    ls1_once_fans(lo, hi, f);
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int base = blockIdx.x * 32;
    const int j0 = base + wave * 2;
    if (count == 1) {
        ls1_once_gu_body<1, true>(type, gate, up, rb, id, xq, xd, tile, limit, used, recip, ff, k, j0, f, lane, group);
    } else if (count == 2) {
        ls1_once_gu_body<2, true>(type, gate, up, rb, id, xq, xd, tile, limit, used, recip, ff, k, j0, f, lane, group);
    } else if (count == 3) {
        ls1_once_gu_body<3, true>(type, gate, up, rb, id, xq, xd, tile, limit, used, recip, ff, k, j0, f, lane, group);
    } else {
        ls1_once_gu_body<4, true>(type, gate, up, rb, id, xq, xd, tile, limit, used, recip, ff, k, j0, f, lane, group);
    }
    __syncthreads();
    if (wave >= count) return;
    const int slot = wave == 0 ? (lo >> 24) : ((hi >> ((wave - 1) * 8)) & 0xffu);
    const int dst = slot * ff + base;
    const float* xb = tile + wave * 32;
    // Same ordered comparison as superroc_fp4_k_q8_1_quant. The first
    // signed maximum wins; all-zero blocks retain positive zero.
    float peak = 0.f, signed_peak = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float v = xb[j];
        const float a = fabsf(v);
        if (a > peak) {
            peak = a;
            signed_peak = v;
        }
    }
    const float d = signed_peak / 127.f;
    const float inv = d != 0.f ? 1.f / d : 0.f;
    if (lane == 0) hd[dst >> 5] = d;
    hs[dst + lane] = xb[lane];
    hq[dst + lane] = static_cast<int8_t>(roundf(xb[lane] * inv));
}

// The stream's Q8 scratch may also hold an incoming activation. A fused
// launch cannot safely overwrite any part of its input. Stay on the
// existing two launches for internal quantization or overlapping buffers.
static bool fn_disjoint32(const void* a, size_t na, const void* b, size_t nb) {
    const uintptr_t x = reinterpret_cast<uintptr_t>(a);
    const uintptr_t y = reinterpret_cast<uintptr_t>(b);
    return x < y ? y - x >= na : x - y >= nb;
}

// Flash Next only. One wave still owns a grouped pair, with an independent
// half-wave per row. The cross-half addition from ls1_lane0_sum now happens
// locally. Lanes 0 and 16 consume the two independent reduction results.
__device__ __forceinline__ float fn_gu_sum16_38(float s) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    union Bits {
        float f;
        unsigned u;
    };
    Bits a;
    Bits b;
    a.f = s;
    b.u = __builtin_amdgcn_permlane16(0u, a.u, 0xfedcba98u, 0x76543210u, false, false);
    a.f = a.f + b.f;
    b.u = __builtin_amdgcn_permlane16(0u, a.u, 0xba987654u, 0x3210fedcu, false, false);
    a.f = a.f + b.f;
    b.u = __builtin_amdgcn_permlane16(0u, a.u, 0x98765432u, 0x10fedcbau, false, false);
    a.f = a.f + b.f;
    b.u = __builtin_amdgcn_permlane16(0u, a.u, 0x87654321u, 0x0fedcba9u, false, false);
    a.f = a.f + b.f;
    return a.f;
}

// The expert stage of superroc_fp4_expert_ffn_dev_batch_all for the 2048-wide family (512-wide
// experts, 256 of them): every launch walks an expert's rows in file order, so the weights stream.
// A record names one expert and up to four slots that use it. Slot n_slots + t is row t's shared
// expert; its records come after the routed ones, four rows each. Every sum keeps the order of
// superroc_fp4_k_moe_gate_up_all and superroc_fp4_k_moe_down_all, so the output is bit-identical.
__device__ __forceinline__ int moe_ordered_record(const unsigned long long * recs, int y, int n_slots, int rows, int n_used,
                                                  int * id, int * slot, int * token) {
    if (y < n_slots) {
        unsigned lo, hi;
        ls1_once_rec(recs, lo, hi);
        if (y >= (int) lo) {
            return 0;
        }
        ls1_once_rec(recs + 1 + y, lo, hi);
        ls1_once_fans(lo, hi, slot);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            token[m] = slot[m] / n_used;
        }
        *id = (int) (lo & 0xffffu);
        return (int) ((lo >> 16) & 0xffu);
    }
    const int first = (y - n_slots) * 4;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        token[m] = first + m;
        slot[m] = n_slots + first + m;
    }
    *id = 0;
    return min(rows - first, 4);
}

// One gate/up row against F activation rows, on one wave.
template <bool Fast, int F>
__device__ __forceinline__ void moe_ordered_gate_up_row(const uint8_t * gate, const uint8_t * up, const int8_t * xq,
                                                        const float * xd, const int * token, const int * slot, int j,
                                                        int lane, float * hs, float limit) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr int kType = Fast ? SUPERROC_FP4_Q4_0_ROCMFP4_FAST : SUPERROC_FP4_Q4_0_ROCMFP4;
    constexpr int kBlock = Fast ? 17 : 18;
    float g[F]{};
#pragma unroll 1
    for (int proj = 0; proj < 2; ++proj) {
        const uint8_t * w = proj != 0 ? up : gate;
        float half[2][F]{};
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int qb = lane + step * 32;
            const ls1_blk32 c = ls1_load_blk32(kType, w + qb * kBlock);
#pragma unroll
            for (int m = 0; m < F; ++m) {
                const int b = token[m] * 64 + qb;
                float & sum = half[step][m];
                sum += ls1_once_dot<false>(c, reinterpret_cast<const int *>(xq + b * 32), xd[b]);
                // Finish each sum here: left alone the compiler loads every block
                // first and runs out of registers.
                asm volatile("" : "+v"(sum));
            }
        }
#pragma unroll
        for (int m = 0; m < F; ++m) {
            const float v = (0.f + ls1_lane0_sum(half[0][m])) + ls1_lane0_sum(half[1][m]);
            if (proj == 0) {
                g[m] = v;
            } else if (lane == 0) {
                hs[slot[m] * 512 + j] = superroc_fp4_swiglu_elem(g[m], v, limit);
            }
        }
    }
}

template <bool Fast>
__global__ void superroc_fp4_k_moe_ordered_gate_up(const uint8_t * gate, const uint8_t * up, const uint8_t * gate_s,
                                                   const uint8_t * up_s, const unsigned long long * recs, const int8_t * xq,
                                                   const float * xd, float * hs, float limit, int rows, int n_used) {
    constexpr size_t kRow = 64 * (Fast ? 17 : 18);
    const int y = (int) blockIdx.y;
    const int n_slots = rows * n_used;
    int id, slot[4], token[4];
    const int cnt = moe_ordered_record(recs, y, n_slots, rows, n_used, &id, slot, token);
    if (cnt <= 0) {
        return;
    }
    const int lane = (int) threadIdx.x & 31;
    const int j = (int) blockIdx.x * ((int) blockDim.x >> 5) + ((int) threadIdx.x >> 5);
    const size_t off = ((size_t) id * 512 + (size_t) j) * kRow;
    const uint8_t * g = (y < n_slots ? gate : gate_s) + off;
    const uint8_t * u = (y < n_slots ? up : up_s) + off;
    if (cnt == 1) {
        moe_ordered_gate_up_row<Fast, 1>(g, u, xq, xd, token, slot, j, lane, hs, limit);
    } else if (cnt == 2) {
        moe_ordered_gate_up_row<Fast, 2>(g, u, xq, xd, token, slot, j, lane, hs, limit);
    } else if (cnt == 3) {
        moe_ordered_gate_up_row<Fast, 3>(g, u, xq, xd, token, slot, j, lane, hs, limit);
    } else {
        moe_ordered_gate_up_row<Fast, 4>(g, u, xq, xd, token, slot, j, lane, hs, limit);
    }
}

template <int F>
__device__ __forceinline__ void moe_ordered_down_row(const ls1_blk32 & c, const int8_t * hq, const float * hd, int qb,
                                                     const int * slot, float * part, int j) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#pragma unroll
    for (int m = 0; m < F; ++m) {
        const int b = slot[m] * 16 + qb;
        const float d = ls1_once_dot<false>(c, reinterpret_cast<const int *>(hq + b * 32), hd[b]);
        const float v = fn_gu_sum16_38((0.f + d) + 0.f);
        if (qb == 0) {
            part[slot[m] * 2048 + j] = v;
        }
    }
}

template <bool Fast>
__global__ void superroc_fp4_k_moe_ordered_down(const uint8_t * down, const uint8_t * down_s, const unsigned long long * recs,
                                                const int8_t * hq, const float * hd, float * part, int rows, int n_used) {
    constexpr int kType = Fast ? SUPERROC_FP4_Q4_0_ROCMFP4_FAST : SUPERROC_FP4_Q4_0_ROCMFP4;
    constexpr int kBlock = Fast ? 17 : 18;
    const int y = (int) blockIdx.y;
    const int n_slots = rows * n_used;
    int id, slot[4], token[4];
    const int cnt = moe_ordered_record(recs, y, n_slots, rows, n_used, &id, slot, token);
    if (cnt <= 0) {
        return;
    }
    const int qb = (int) threadIdx.x & 15;
    const int j = (int) blockIdx.x * ((int) blockDim.x >> 4) + ((int) threadIdx.x >> 4);
    const uint8_t * w = (y < n_slots ? down : down_s) + ((size_t) id * 2048 + (size_t) j) * (16 * kBlock);
    const ls1_blk32 c = ls1_load_blk32(kType, w + qb * kBlock);
    if (cnt == 1) {
        moe_ordered_down_row<1>(c, hq, hd, qb, slot, part, j);
    } else if (cnt == 2) {
        moe_ordered_down_row<2>(c, hq, hd, qb, slot, part, j);
    } else if (cnt == 3) {
        moe_ordered_down_row<3>(c, hq, hd, qb, slot, part, j);
    } else {
        moe_ordered_down_row<4>(c, hq, hd, qb, slot, part, j);
    }
}

// The weighted sum in slot order and the shared expert, as superroc_fp4_k_moe_down_all adds them.
__global__ void superroc_fp4_k_moe_ordered_sum(const float * part, const float * weights, const float * sig, float * out,
                                               int rows, int n_used) {
    const int t = (int) blockIdx.y;
    const int j = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    float acc = 0.f;
    for (int s = 0; s < n_used; ++s) {
        const int f = t * n_used + s;
        acc += weights[f] * part[(size_t) f * 2048 + (size_t) j];
    }
    float acc_s = 0.f;
    acc_s += sig[t] * part[(size_t) (rows * n_used + t) * 2048 + (size_t) j];
    out[(size_t) t * 2048 + (size_t) j] = acc + acc_s;
}

static void moe_ordered_gate_up(bool fast, const void * gate, const void * up, const void * gate_s, const void * up_s,
                                const unsigned long long * recs, const int8_t * xq, const float * xd, float * hs, float limit,
                                int rows, int n_used, hipStream_t stream) {
    const auto * g = (const uint8_t *) gate;
    const auto * u = (const uint8_t *) up;
    const auto * gs = (const uint8_t *) gate_s;
    const auto * us = (const uint8_t *) up_s;
    const dim3 grid(128, (unsigned) (rows * n_used + (rows + 3) / 4));
    if (fast) {
        superroc_fp4_k_moe_ordered_gate_up<true><<<grid, 128, 0, stream>>>(g, u, gs, us, recs, xq, xd, hs, limit, rows, n_used);
    } else {
        superroc_fp4_k_moe_ordered_gate_up<false><<<grid, 128, 0, stream>>>(g, u, gs, us, recs, xq, xd, hs, limit, rows, n_used);
    }
}

// Without `out` the slots' outputs stay in `part` for the caller's own sum.
static void moe_ordered_down(bool fast, const void * down, const void * down_s, const unsigned long long * recs,
                             const int8_t * hq, const float * hd, const float * weights, const float * sig, float * part,
                             float * out, int rows, int n_used, hipStream_t stream) {
    const dim3 grid(256, (unsigned) (rows * n_used + (rows + 3) / 4));
    if (fast) {
        superroc_fp4_k_moe_ordered_down<true><<<grid, 128, 0, stream>>>((const uint8_t *) down, (const uint8_t *) down_s, recs, hq, hd, part, rows, n_used);
    } else {
        superroc_fp4_k_moe_ordered_down<false><<<grid, 128, 0, stream>>>((const uint8_t *) down, (const uint8_t *) down_s, recs, hq, hd, part, rows, n_used);
    }
    if (out != nullptr) {
        superroc_fp4_k_moe_ordered_sum<<<dim3(16, (unsigned) rows), 128, 0, stream>>>(part, weights, sig, out, rows, n_used);
    }
}

template<int F, bool AddUpper = false>
__device__ __forceinline__ void fn_gu_step38(
        const uint8_t* w, const int8_t* xq, const float* xd, int qb,
        const int* token, float* acc) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const ls1_blk32 c = ls1_load_blk32(SUPERROC_FP4_Q4_0_ROCMFP4_FAST, w + qb * 34);
#pragma unroll
    for (int m = 0; m < F; ++m) {
        const int b = token[m] * 80 + qb;
        const int* q = reinterpret_cast<const int*>(xq + b * 32);
        const float d = ls1_once_dot<false>(c, q, xd[b]);
        // The upper 16 lanes of each original wave had their own zero seed.
        acc[m] += AddUpper ? (0.f + d) : d;
        // With more than two inputs the registers can run out when every
        // block is loaded first, see early_sums of ls1_verify_dot2.
        if constexpr (F > 2) asm volatile("" : "+v"(acc[m]));
    }
}

template<int F, int Used = 7>
__device__ __forceinline__ void fn_gu_body38(
        const uint8_t* gate, const uint8_t* up, const int8_t* xq, const float* xd,
        float* hs, float limit, const int* f, int j, int l) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(F >= 1 && F <= 4);
    static_assert(Used == 6 || Used == 7 || Used == 8 || Used == 10, "slots per token");
    int token[F];
#pragma unroll
    for (int m = 0; m < F; ++m) token[m] = (f[m] * ((65536 + Used - 1) / Used)) >> 16;

    // Keep only the reduced gate across projections. Trade a second read of
    // the small Q8 input for shorter live ranges of the unpacked weight data.
    float g[F]{};
#pragma unroll 1
    for (int proj = 0; proj < 2; ++proj) {
        const uint8_t* w = proj ? up : gate;
        float even[F]{}, odd[F]{};
        fn_gu_step38<F>(w, xq, xd, l, token, even);
        fn_gu_step38<F>(w, xq, xd, l + 64, token, even);
        fn_gu_step38<F, true>(w, xq, xd, l + 16, token, even);
        fn_gu_step38<F>(w, xq, xd, l + 32, token, odd);
        fn_gu_step38<F, true>(w, xq, xd, l + 48, token, odd);
#pragma unroll
        for (int m = 0; m < F; ++m) {
            const float v = (0.f + fn_gu_sum16_38(even[m])) + fn_gu_sum16_38(odd[m]);
            if (!proj) g[m] = v;
            else if (!l) hs[f[m] * 640 + j] = superroc_fp4_swiglu_elem(g[m], v, limit);
        }
    }
}

template<int Cap, int Used = 7>
__global__ void fn_once_gu38(const uint8_t* gate, const uint8_t* up,
                             const unsigned long long* recs, const int8_t* xq,
                             const float* xd, float* hs, float limit) {
    unsigned lo, hi;
    ls1_once_rec(recs, lo, hi);
    if (blockIdx.y >= lo) return;
    ls1_once_rec(recs + blockIdx.y + 1, lo, hi);
    const int id = int(lo & 0xffffu);
    const int cnt = int((lo >> 16) & 0xffu);
    int f[4];
    ls1_once_fans(lo, hi, f);
    const int l = int(threadIdx.x) & 15;
    const int j = int(blockIdx.x) * (int(blockDim.x) >> 4) + (int(threadIdx.x) >> 4);
    const size_t off = ls1_grouped_row(id, 640, j, 1360, 17, 2);
    gate += off;
    up += off;
    static_assert(Cap == 2 || Cap == 4);
    if constexpr (Cap == 2) {
        // Avoid dynamic private array indexing and compiling any larger fan
        // case into this kernel, even when an expert is reused four times.
#pragma unroll 1
        for (int base = 0; base < cnt; base += 2) {
            const int pair[2] = {base ? f[2] : f[0], base ? f[3] : f[1]};
            if (cnt - base == 1) fn_gu_body38<1, Used>(gate, up, xq, xd, hs, limit, pair, j, l);
            else fn_gu_body38<2, Used>(gate, up, xq, xd, hs, limit, pair, j, l);
        }
    } else if (cnt == 1) {
        fn_gu_body38<1, Used>(gate, up, xq, xd, hs, limit, f, j, l);
    } else if (cnt == 2) {
        fn_gu_body38<2, Used>(gate, up, xq, xd, hs, limit, f, j, l);
    } else if (cnt == 3) {
        fn_gu_body38<3, Used>(gate, up, xq, xd, hs, limit, f, j, l);
    } else {
        fn_gu_body38<4, Used>(gate, up, xq, xd, hs, limit, f, j, l);
    }
}

// One wave per record and pair of rows.
template<bool Flash, bool Tail35 = false, bool Int35 = false>
__global__ void superroc_fp4_k_moe_gu_once(int qtype, const uint8_t * gate, const uint8_t * up, size_t rb_k,
                      const unsigned long long * recs, const int8_t * xq, const float * xd, float * hs, float limit,
                      int n_used, int recip, int n_ff, int k, int group) {
    // Specialize only the Flash Next seven-expert verification layout.
    if constexpr (Flash) {
        qtype = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
        rb_k = 1360;
        n_used = 7;
        recip = (65536 + 6) / 7;
        n_ff = 640;
        k = 2560;
        group = 2;
    }
    unsigned lo, hi;
    ls1_once_rec(recs, lo, hi);
    const int g = (int) blockIdx.y;
    if (g >= (int) lo) {
        return;
    }
    ls1_once_rec(recs + g + 1, lo, hi);
    const int id = (int) (lo & 0xffffu);
    const int cnt = (int) ((lo >> 16) & 0xffu);
    int f[4];
    ls1_once_fans(lo, hi, f);
    static_assert((!Tail35 && !Int35) || Flash);
    const int lane = Tail35 ? int(threadIdx.x) & 31 : int(threadIdx.x);
    const int j0 = Tail35 ? (int(blockIdx.x) * (int(blockDim.x) >> 5) +
                             (int(threadIdx.x) >> 5)) * 2 : int(blockIdx.x) * 2;
    if (cnt == 1) {
        ls1_once_gu_body<1, false, Tail35, Int35>(qtype, gate, up, rb_k, id, xq, xd, hs, limit, n_used, recip, n_ff, k, j0, f, lane, group);
    } else if (cnt == 2) {
        ls1_once_gu_body<2, false, Tail35, Int35>(qtype, gate, up, rb_k, id, xq, xd, hs, limit, n_used, recip, n_ff, k, j0, f, lane, group);
    } else if (cnt == 3) {
        ls1_once_gu_body<3, false, Tail35, Int35>(qtype, gate, up, rb_k, id, xq, xd, hs, limit, n_used, recip, n_ff, k, j0, f, lane, group);
    } else {
        ls1_once_gu_body<4, false, Tail35, Int35>(qtype, gate, up, rb_k, id, xq, xd, hs, limit, n_used, recip, n_ff, k, j0, f, lane, group);
    }
}

template <int F, bool Int35 = false>
__device__ __forceinline__ void ls1_once_down_step(int qtype, const uint8_t * w0, const uint8_t * w1, bool has1,
                                             const int8_t * hq, const float * hd, int n_ff, int nb, int tsz, int qb,
                                             const int * f, float * s0, float * s1) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const size_t bo = (size_t) qb * (size_t) tsz;
    const ls1_blk32 c0 = ls1_load_blk32(qtype, w0 + bo);
    const ls1_blk32 c1 = has1 ? ls1_load_blk32(qtype, w1 + bo) : c0;
#pragma unroll
    for (int m = 0; m < F; ++m) {
        const int * q8 = (const int *) (hq + (size_t) f[m] * (size_t) n_ff + (size_t) qb * 32);
        int q[8];
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            q[l] = q8[l];
        }
        const float d = hd[(size_t) f[m] * (size_t) nb + (size_t) qb];
        s0[m] += ls1_once_dot<Int35>(c0, q, d);
        if (has1) {
            s1[m] += ls1_once_dot<Int35>(c1, q, d);
        }
    }
}

template <int F, bool Int35 = false>
__device__ __forceinline__ void ls1_once_down_rec(int qtype, const uint8_t * w0, const uint8_t * w1, bool has1,
                                            const int8_t * hq, const float * hd, int n_ff, int nb, int tsz, int lane,
                                            const int * f, float * parts) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int nsteps = nb >> 5;
    const int tail = nb & 31;
    float e0[F], e1[F], o0[F], o1[F];
#pragma unroll
    for (int m = 0; m < F; ++m) {
        e0[m] = e1[m] = o0[m] = o1[m] = 0.f;
    }
    int c = 0;
    for (; c + 1 < nsteps; c += 2) {
        ls1_once_down_step<F, Int35>(qtype, w0, w1, has1, hq, hd, n_ff, nb, tsz, lane + (c << 5), f, e0, e1);
        ls1_once_down_step<F, Int35>(qtype, w0, w1, has1, hq, hd, n_ff, nb, tsz, lane + ((c + 1) << 5), f, o0, o1);
    }
    if (c < nsteps) {
        ls1_once_down_step<F, Int35>(qtype, w0, w1, has1, hq, hd, n_ff, nb, tsz, lane + (c << 5), f, e0, e1);
        ++c;
    }
    if (tail != 0 && lane < tail) {
        if ((c & 1) == 0) {
            ls1_once_down_step<F, Int35>(qtype, w0, w1, has1, hq, hd, n_ff, nb, tsz, lane + (c << 5), f, e0, e1);
        } else {
            ls1_once_down_step<F, Int35>(qtype, w0, w1, has1, hq, hd, n_ff, nb, tsz, lane + (c << 5), f, o0, o1);
        }
    }
#pragma unroll
    for (int m = 0; m < F; ++m) {
        const float p0 = ls1_row_sum(e0[m], o0[m], nb);
        const float p1 = has1 ? ls1_row_sum(e1[m], o1[m], nb) : 0.f;
        if (lane == 0) {
            parts[f[m]] = p0;
            parts[SUPERROC_FP4_ONCE_MAX_SLOTS + f[m]] = p1;
        }
    }
}

template <bool TokenLanes>
__global__ void superroc_fp4_k_moe_down_once(int qtype, const uint8_t * down, size_t rb_ff, const unsigned long long * recs,
                        const float * weights_d, const int8_t * hq, const float * hd, float * y, int n_used, int k,
                        int n_ff, int m, int group) {
    __shared__ float parts[2 * SUPERROC_FP4_ONCE_MAX_SLOTS];
    const int lane = (int) threadIdx.x;
    const int tsz = superroc_fp4_type_size(qtype);
    const int stride = tsz * group;
    const int nb = n_ff >> 5;
    const int npair = (k + 1) >> 1;
    unsigned lo, hi;
    ls1_once_rec(recs, lo, hi);
    const int ngroups = (int) lo;
    for (int pair = (int) blockIdx.x; pair < npair; pair += (int) gridDim.x) {
        const int j0 = pair << 1;
        const int j1 = j0 + 1;
        const bool has1 = j1 < k;
        for (int g = 0; g < ngroups; ++g) {
            ls1_once_rec(recs + g + 1, lo, hi);
            const int id = (int) (lo & 0xffffu);
            const uint8_t * w0 = down + ls1_grouped_row(id, k, j0, rb_ff, tsz, group);
            const uint8_t * w1 = down + ls1_grouped_row(id, k, j1, rb_ff, tsz, group);
            const int cnt = (int) ((lo >> 16) & 0xffu);
            int f[4];
            ls1_once_fans(lo, hi, f);
            if (cnt == 1) {
                ls1_once_down_rec<1>(qtype, w0, w1, has1, hq, hd, n_ff, nb, stride, lane, f, parts);
            } else if (cnt == 2) {
                ls1_once_down_rec<2>(qtype, w0, w1, has1, hq, hd, n_ff, nb, stride, lane, f, parts);
            } else if (cnt == 3) {
                ls1_once_down_rec<3>(qtype, w0, w1, has1, hq, hd, n_ff, nb, stride, lane, f, parts);
            } else {
                ls1_once_down_rec<4>(qtype, w0, w1, has1, hq, hd, n_ff, nb, stride, lane, f, parts);
            }
        }
        // Lane 0 wrote every routed contribution. Make them visible before
        // assigning one token to each of the first m lanes. Keep the original
        // slot order and independent accumulators for both output columns.
        if constexpr (TokenLanes) __syncthreads();
        if (TokenLanes || lane == 0) {
            const int first = TokenLanes ? lane : 0;
            const int step = TokenLanes ? (int) blockDim.x : 1;
            for (int t = first; t < m; t += step) {
                int s = t * n_used;
                float a0 = 0.f;
                float a1 = 0.f;
                for (int slot = 0; slot < n_used; ++slot, ++s) {
                    const float wv = weights_d[s];
                    if (wv == 0.f) continue;   // an empty slot has no part
                    a0 += wv * parts[s];
                    a1 += wv * parts[SUPERROC_FP4_ONCE_MAX_SLOTS + s];
                }
                y[(size_t) t * (size_t) k + (size_t) j0] = a0;
                if (has1) {
                    y[(size_t) t * (size_t) k + (size_t) j1] = a1;
                }
            }
        }
        // An underfilled grid can reuse parts for another output pair.
        if constexpr (TokenLanes) __syncthreads();
    }
}

// DOWN27 specialized to 640 FAST weights per row, six to ten slots per token
// and two interleaved rows. A CTA owns one output pair. The PLAN33 or
// serial records partition the slots, so the waves can fill parts in any
// order. Only the final accumulation must run in the original slot order.
template<bool Int35, int Used = 7>
__global__ void fn_wide34_down(const uint8_t* down, const unsigned long long* recs,
                               const float* weights_d, const int8_t* hq,
                               const float* hd, float* y, int m) {
    static_assert(Used == 6 || Used == 7 || Used == 8 || Used == 10, "slots per token");
    constexpr int type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
    constexpr int k = 2560, ff = 640, nb = 20, tsz = 17, group = 2;
    constexpr int stride = tsz * group, rb = tsz * nb;
    __shared__ float parts[2 * SUPERROC_FP4_ONCE_MAX_SLOTS];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int waves = blockDim.x >> 5;
    const int j0 = int(blockIdx.x) * 2;
    unsigned lo, hi;
    ls1_once_rec(recs, lo, hi);
    const int ngroups = int(lo);
    for (int g = wave; g < ngroups; g += waves) {
        ls1_once_rec(recs + g + 1, lo, hi);
        const int id = int(lo & 0xffffu);
        const int cnt = int((lo >> 16) & 0xffu);
        const uint8_t* w0 = down + ls1_grouped_row(id, k, j0, rb, tsz, group);
        const uint8_t* w1 = w0 + tsz;
        int f[4];
        ls1_once_fans(lo, hi, f);
        if (cnt == 1) {
            ls1_once_down_rec<1, Int35>(type, w0, w1, true, hq, hd, ff, nb, stride, lane, f, parts);
        } else if (cnt == 2) {
            ls1_once_down_rec<2, Int35>(type, w0, w1, true, hq, hd, ff, nb, stride, lane, f, parts);
        } else if (cnt == 3) {
            ls1_once_down_rec<3, Int35>(type, w0, w1, true, hq, hd, ff, nb, stride, lane, f, parts);
        } else {
            ls1_once_down_rec<4, Int35>(type, w0, w1, true, hq, hd, ff, nb, stride, lane, f, parts);
        }
    }
    // Only LDS crosses waves. No CTA reuses parts, so no trailing barrier.
    __syncthreads();
    if (int(threadIdx.x) < m) {
        const int t = int(threadIdx.x);
        int s = t * Used;
        float a0 = 0.f;
        float a1 = 0.f;
#pragma unroll
        for (int slot = 0; slot < Used; ++slot, ++s) {
            const float wv = weights_d[s];
            // A slot without an expert left its parts unwritten.
            const bool in = wv != 0.f;
            a0 += wv * (in ? parts[s] : 0.f);
            a1 += wv * (in ? parts[SUPERROC_FP4_ONCE_MAX_SLOTS + s] : 0.f);
        }
        y[(size_t)t * k + j0] = a0;
        y[(size_t)t * k + j0 + 1] = a1;
    }
}

// Qwen4 grouped FAST. Two 32-lane waves cover at most 64 slots.
// Eight ballot planes identify all 256 experts. A leader every fourth
// occurrence reproduces the serial record split and insertion order.
// Union writes the layout of superroc_fp4_k_moe_union_plan instead: experts
// in first-seen order, each with all of its slots in ascending order.
template<int Waves, bool Union>
__global__ void __launch_bounds__(32 * Waves)
q4_plan65(const int* ids, int slots, int experts,
          std::conditional_t<Union, int, unsigned long long>* rec, int* rc) {
    static_assert(Waves == 1 || Waves == 2);
    __shared__ unsigned planes[2][9];
    __shared__ unsigned errors[2], starts[2];
    const unsigned tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
    // A slot without an expert joins no group. The others compare their ids
    // among themselves only.
    const bool mine_in = tid < static_cast<unsigned>(slots);
    const int raw = mine_in ? ids[tid] : 0;
    const bool live = mine_in && raw != SUPERROC_FP4_NO_EXPERT;
    const bool bad = live && (raw < 0 || raw >= experts);
    const unsigned id = !live || bad ? 0u : static_cast<unsigned>(raw);
    unsigned invalid = static_cast<unsigned>(__ballot(bad));
    const unsigned lives = static_cast<unsigned>(__ballot(live));
    unsigned local = lives;
    unsigned mine = 0;
#pragma unroll
    for (unsigned b = 0; b < 8; ++b) {
        const bool bit = (id & (1u << b)) != 0;
        const unsigned ones = static_cast<unsigned>(__ballot(bit));
        local &= bit ? ones : ~ones;
        if (lane == b) mine = ones;
    }
    using Mask = unsigned long long;
    Mask same = local;
    if constexpr (Waves == 2) {
        if (lane == 8) mine = lives;
        if (lane <= 8) planes[wave][lane] = mine;
        if (lane == 0) errors[wave] = invalid;
        __syncthreads();
        unsigned peer = planes[wave ^ 1u][8];
#pragma unroll
        for (unsigned b = 0; b < 8; ++b) {
            const unsigned ones = planes[wave ^ 1u][b];
            peer &= (id & (1u << b)) ? ones : ~ones;
        }
        same = wave ? (Mask(local) << 32) | peer : (Mask(peer) << 32) | local;
        invalid |= errors[wave ^ 1u];
    }
    if (slots < 64) same &= (1ull << slots) - 1ull;
    const Mask lower = (1ull << tid) - 1ull;
    if constexpr (Union) {
        const unsigned heads = static_cast<unsigned>(__ballot(live && (same & lower) == 0));
        Mask firsts = heads;
        if constexpr (Waves == 2) {
            if (lane == 0) starts[wave] = heads;
            __syncthreads();
            firsts = (Mask(starts[1]) << 32) | starts[0];
        }
        if (tid == 0) {
            rec[0] = __builtin_popcountll(firsts);
            if (invalid) *rc = SUPERROC_FP4_ERR_ARG;
        }
        if (!live) return;
        const int head = __builtin_ctzll(same);
        const int d = __builtin_popcountll(firsts & ((1ull << head) - 1ull));
        const int nth = __builtin_popcountll(same & lower);
        rec[kUnionPlanHead + d * kUnionPlanStride + nth] = static_cast<int>(tid);
        if (nth == 0) {
            rec[1 + d] = static_cast<int>(id);
            rec[65 + d] = __builtin_popcountll(same);
        }
        return;
    }
    const bool owner = live && ((__builtin_popcountll(same & lower) & 3) == 0);
    const unsigned leaders = static_cast<unsigned>(__ballot(owner));
    unsigned index = __builtin_popcount(leaders & ((1u << lane) - 1u));
    unsigned count = __builtin_popcount(leaders);
    if constexpr (Waves == 2) {
        if (lane == 0) starts[wave] = count;
        __syncthreads();
        if (wave) index += starts[0];
        else count += starts[1];
    }
    if (tid == 0) {
        rec[0] = count;
        if (invalid) *rc = SUPERROC_FP4_ERR_ARG;
    }
    if (!owner) return;
    Mask rest = same & ~lower;
    const int remaining = __builtin_popcountll(rest);
    const int fans = remaining < 4 ? remaining : 4;
    Mask packed = id | (Mask(fans) << 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (rest) {
            packed |= Mask(__builtin_ctzll(rest)) << (24 + i * 8);
            rest &= rest - 1ull;
        }
    }
    rec[index + 1] = packed;
}

static void launch_plan65(const int* ids, int slots, int experts,
                          unsigned long long* rec, int* rc, hipStream_t stream) {
    if (slots <= 32)
        q4_plan65<1, false><<<1, 32, 0, stream>>>(ids, slots, experts, rec, rc);
    else
        q4_plan65<2, false><<<1, 64, 0, stream>>>(ids, slots, experts, rec, rc);
}

// superroc_fp4_moe_union_plan_only for up to 256 experts: the same plan, every slot placed by its own thread.
extern "C" int superroc_fp4_moe_union_plan_planes(const int* ids_d, int rows, int n_used, int n_expert,
                                                  int* plan_d, int* rc_d, hipStream_t stream) {
    if (n_expert > 256) {
        return superroc_fp4_moe_union_plan_only(ids_d, rows, n_used, n_expert, plan_d, rc_d, stream);
    }
    if (ids_d == nullptr || plan_d == nullptr || rc_d == nullptr || rows < 1 || rows > 8 || n_used <= 0 ||
        n_used > 8 || n_expert <= 0) {
        return SUPERROC_FP4_ERR_ARG;
    }
    const int slots = rows * n_used;
    if (slots <= 32) {
        q4_plan65<1, true><<<1, 32, 0, stream>>>(ids_d, slots, n_expert, plan_d, rc_d);
    } else {
        q4_plan65<2, true><<<1, 64, 0, stream>>>(ids_d, slots, n_expert, plan_d, rc_d);
    }
    return ls1_chk("moe union plan (planes)");
}

// Test entry point. Both planners consume the same device ID buffer.
// Only the count and occupied records belong to the output contract.
// Test entry: the records of a serial planner and of the parallel one. small
// takes the serial planner of passes of 2 to 8 rows, else that of wider ones.
extern "C" int superroc_fp4_plan65_compare(const int* ids, int slots, int experts, int small,
        unsigned long long* serial, unsigned long long* parallel, int* errors, hipStream_t stream) {
    if (!ids || !serial || !parallel || !errors || slots < 1 || slots > 64 ||
        experts < 1 || experts > 256) return SUPERROC_FP4_ERR_ARG;
    if (small) {
        superroc_fp4_k_moe_group_small<<<1, 128, 0, stream>>>(ids, slots, experts, serial, errors);
    } else {
        superroc_fp4_k_moe_group_once<<<1, 128, 0, stream>>>(ids, slots, experts, serial, errors);
    }
    launch_plan65(ids, slots, experts, parallel, errors + 1, stream);
    return ls1_chk("plan65 record check");
}

// Qwen4 FAST stores 32 values as 4 packed dwords and one scale byte.
// Every interleaved row pair starts on a dword boundary and its length is
// a multiple of four. The five aligned words enclosing any one block
// therefore lie wholly inside the pair, even for its first and last block.
// No pointer assumes vector alignment, and no read needs tail padding.
__device__ __forceinline__ ls1_blk32 q4_load83(const uint8_t* p) {
    const unsigned shift = unsigned(reinterpret_cast<uintptr_t>(p) & 3u);
    const auto* a = static_cast<const uint8_t*>(__builtin_assume_aligned(p - shift, 4));
    uint32_t w[5];
    __builtin_memcpy(w, a, 4 * sizeof(uint32_t));
    __builtin_memcpy(w + 4, a + 16, sizeof(uint32_t));
    ls1_blk32 out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int v = __builtin_amdgcn_alignbyte(w[i + 1], w[i], shift);
        const int2 codes = ls1_fp4_codebook16(v);
        out.vx[i] = codes.x;
        out.vy[i] = codes.y;
    }
    out.shi = out.slo = superroc_fp4_ue4m3_half(uint8_t(w[4] >> (shift * 8)));
    return out;
}

// Each FAST matrix stores 256*512*2048/32 contiguous 16-byte code
// vectors followed by one 8-bit scale per vector, in identical row order.
// Both projection shapes have exactly this many blocks.
__device__ __forceinline__ ls1_blk32 q4_panel129(const uint8_t* packed, int index) {
    constexpr int scale_offset = 256 * 512 * 2048 / 2;
    const uint4 payload = reinterpret_cast<const uint4*>(packed)[index];
    const unsigned words[] = {payload.x, payload.y, payload.z, payload.w};
    ls1_blk32 c;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int2 codes = ls1_fp4_codebook16(words[i]);
        c.vx[i] = codes.x;
        c.vy[i] = codes.y;
    }
    c.slo = c.shi = superroc_fp4_ue4m3_half(packed[scale_offset + index]);
    return c;
}

// A 21-byte block of 5-bit weights: signed bytes -31 to 31, one scale.
__device__ __forceinline__ ls1_blk32 q4_load5(const uint8_t* blk) {
    ls1_blk32 c;
    const unsigned high = unsigned(ls1_ld32(blk + 16));
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned w = unsigned(ls1_ld32(blk + 4 * l));
        c.vx[l] = int(::superroc::core::Fp5Codes(
            ::superroc::core::Fp5Levels(w, high >> (4 * l))));
        c.vy[l] = int(::superroc::core::Fp5Codes(
            ::superroc::core::Fp5Levels(w >> 4, high >> (16 + 4 * l))));
    }
    c.slo = c.shi = ::superroc::core::Fp5ScaleOf(blk[20]);
    return c;
}

// One half-wave per gate/up row. A full 2048-element input spans
// exactly two 32-block reductions, with no partial third pass.
template<int F, bool Aligned83, bool Panel, bool AddUpper = false, bool Five = false>
__device__ __forceinline__ void q4_gu_step65(
        const uint8_t* w, const int8_t* xq, const float* xd, int qb,
        const int* token, float* acc, int first) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    ls1_blk32 c;
    if constexpr (Five) {
        c = q4_load5(w + qb * 42);
    } else {
        c = Panel ? q4_panel129(w, first + qb) :
            Aligned83 ? q4_load83(w + qb * 34) :
            ls1_load_blk32(SUPERROC_FP4_Q4_0_ROCMFP4_FAST, w + qb * 34);
    }
#pragma unroll
    for (int m = 0; m < F; ++m) {
        const int b = token[m] * 64 + qb;
        const int* q = reinterpret_cast<const int*>(xq + b * 32);
        const float d = ls1_once_dot<false>(c, q, xd[b]);
        // The upper 16 lanes of each original wave had their own zero seed.
        acc[m] += AddUpper ? (0.f + d) : d;
        // With more than two inputs the registers can run out when every
        // block is loaded first, see early_sums of ls1_verify_dot2.
        if constexpr (F > 2) asm volatile("" : "+v"(acc[m]));
    }
}

template<int F, bool Aligned83, bool Panel, bool Five = false>
__device__ __forceinline__ void q4_gu_body65(
        const uint8_t* gate, const uint8_t* up, const int8_t* xq, const float* xd,
        float* hs, float limit, const int* f, int j, int l, int first) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(F >= 1 && F <= 4);
    int token[F];
#pragma unroll
    for (int m = 0; m < F; ++m) token[m] = f[m] >> 3;

    // Keep only the reduced gate across projections. Trade a second read of
    // the small Q8 input for shorter live ranges of the unpacked weight data.
    float g[F]{};
#pragma unroll 1
    for (int proj = 0; proj < 2; ++proj) {
        const uint8_t* w = proj ? up : gate;
        float even[F]{}, odd[F]{};
        q4_gu_step65<F, Aligned83, Panel, false, Five>(w, xq, xd, l, token, even, first);
        q4_gu_step65<F, Aligned83, Panel, true, Five>(w, xq, xd, l + 16, token, even, first);
        q4_gu_step65<F, Aligned83, Panel, false, Five>(w, xq, xd, l + 32, token, odd, first);
        q4_gu_step65<F, Aligned83, Panel, true, Five>(w, xq, xd, l + 48, token, odd, first);
#pragma unroll
        for (int m = 0; m < F; ++m) {
            const float v = (0.f + fn_gu_sum16_38(even[m])) + fn_gu_sum16_38(odd[m]);
            if (!proj) g[m] = v;
            else if (!l) hs[f[m] * 512 + j] = superroc_fp4_swiglu_elem(g[m], v, limit);
        }
    }
}

template<int Cap, bool Aligned83 = false, bool Panel = false, bool Five = false>
__global__ void q4_once_gu65(const uint8_t* gate, const uint8_t* up,
                             const unsigned long long* recs, const int8_t* xq,
                             const float* xd, float* hs, float limit) {
    unsigned lo, hi;
    ls1_once_rec(recs, lo, hi);
    if (blockIdx.y >= lo) return;
    ls1_once_rec(recs + blockIdx.y + 1, lo, hi);
    const int id = int(lo & 0xffffu);
    const int cnt = int((lo >> 16) & 0xffu);
    int f[4];
    ls1_once_fans(lo, hi, f);
    const int l = int(threadIdx.x) & 15;
    const int j = int(blockIdx.x) * (int(blockDim.x) >> 4) + (int(threadIdx.x) >> 4);
    static_assert(!Five || (!Aligned83 && !Panel));
    const size_t off = Panel ? 0 : ls1_grouped_row(id, 512, j, Five ? 1344 : 1088, Five ? 21 : 17, 2);
    const int first = Panel ? (id * 512 + j) * 64 : 0;
    gate += off;
    up += off;
    static_assert(Cap == 2 || Cap == 4);
    if constexpr (Cap == 2) {
        // Avoid dynamic private array indexing and compiling any larger fan
        // case into this kernel, even when an expert is reused four times.
#pragma unroll 1
        for (int base = 0; base < cnt; base += 2) {
            const int pair[2] = {base ? f[2] : f[0], base ? f[3] : f[1]};
            if (cnt - base == 1) q4_gu_body65<1, Aligned83, Panel, Five>(gate, up, xq, xd, hs, limit, pair, j, l, first);
            else q4_gu_body65<2, Aligned83, Panel, Five>(gate, up, xq, xd, hs, limit, pair, j, l, first);
        }
    } else if (cnt == 1) {
        q4_gu_body65<1, Aligned83, Panel, Five>(gate, up, xq, xd, hs, limit, f, j, l, first);
    } else if (cnt == 2) {
        q4_gu_body65<2, Aligned83, Panel, Five>(gate, up, xq, xd, hs, limit, f, j, l, first);
    } else if (cnt == 3) {
        q4_gu_body65<3, Aligned83, Panel, Five>(gate, up, xq, xd, hs, limit, f, j, l, first);
    } else {
        q4_gu_body65<4, Aligned83, Panel, Five>(gate, up, xq, xd, hs, limit, f, j, l, first);
    }
}

// Exactly 16 hidden blocks per down row. A half-wave takes each
// interleaved row. Retain both the seed and the zero-partner addition
// from the first step of the 32-lane reduction.
template<int F, bool Aligned83, bool Five = false>
__device__ __forceinline__ void q4_down_rec65(
        const uint8_t* w, const int8_t* hq, const float* hd, int lane,
        const int* f, float* parts) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int qb = lane & 15;
    const int row = lane >> 4;
    ls1_blk32 c;
    if constexpr (Five) {
        c = q4_load5(w + qb * 42 + row * 21);
    } else {
        c = Aligned83 ? q4_load83(w + qb * 34 + row * 17) :
            ls1_load_blk32(SUPERROC_FP4_Q4_0_ROCMFP4_FAST,
                                            w + qb * 34 + row * 17);
    }
#pragma unroll
    for (int m = 0; m < F; ++m) {
        const int b = f[m] * 16 + qb;
        const int* q = reinterpret_cast<const int*>(hq + b * 32);
        const float v = 0.f + ls1_once_dot<false>(c, q, hd[b]);
        const float p = 0.f + fn_gu_sum16_38(v + 0.f);
        if (!qb) parts[row * SUPERROC_FP4_ONCE_MAX_SLOTS + f[m]] = p;
    }
}

template<bool Aligned83, bool Five = false>
__global__ void q4_wide65_down(const uint8_t* down, const unsigned long long* recs,
                               const float* weights_d, const int8_t* hq,
                               const float* hd, float* y, int m) {
    static_assert(!Five || !Aligned83);
    constexpr int k = 2048, nb = 16, tsz = Five ? 21 : 17, group = 2;
    constexpr int rb = tsz * nb;
    __shared__ float parts[2 * SUPERROC_FP4_ONCE_MAX_SLOTS];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int waves = blockDim.x >> 5;
    const int j0 = int(blockIdx.x) * 2;
    unsigned lo, hi;
    ls1_once_rec(recs, lo, hi);
    const int ngroups = int(lo);
    for (int g = wave; g < ngroups; g += waves) {
        ls1_once_rec(recs + g + 1, lo, hi);
        const int id = int(lo & 0xffffu);
        const int cnt = int((lo >> 16) & 0xffu);
        const uint8_t* w0 = down + ls1_grouped_row(id, k, j0, rb, tsz, group);
        int f[4];
        ls1_once_fans(lo, hi, f);
        if (cnt == 1) {
            q4_down_rec65<1, Aligned83, Five>(w0, hq, hd, lane, f, parts);
        } else if (cnt == 2) {
            q4_down_rec65<2, Aligned83, Five>(w0, hq, hd, lane, f, parts);
        } else if (cnt == 3) {
            q4_down_rec65<3, Aligned83, Five>(w0, hq, hd, lane, f, parts);
        } else {
            q4_down_rec65<4, Aligned83, Five>(w0, hq, hd, lane, f, parts);
        }
    }
    // Only LDS crosses waves. No CTA reuses parts, so no trailing barrier.
    __syncthreads();
    if (int(threadIdx.x) < m) {
        const int t = int(threadIdx.x);
        int s = t * 8;
        float a0 = 0.f;
        float a1 = 0.f;
#pragma unroll
        for (int slot = 0; slot < 8; ++slot, ++s) {
            const float wv = weights_d[s];
            // A slot without an expert left its parts unwritten.
            const bool in = wv != 0.f;
            a0 += wv * (in ? parts[s] : 0.f);
            a1 += wv * (in ? parts[SUPERROC_FP4_ONCE_MAX_SLOTS + s] : 0.f);
        }
        y[(size_t)t * k + j0] = a0;
        y[(size_t)t * k + j0 + 1] = a1;
    }
}

// Walk one expert's 2048 output rows consecutively. A wave consumes
// exactly one 544-byte pair and produces an unweighted partial for
// every slot in the record. Disjoint output slots need no atomics.
template<int Fans>
__device__ __forceinline__ void q4_split_rows83(const ls1_blk32& c, const int8_t* hq,
        const float* hd, int qb, const int* f, float* partial, int j) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#pragma unroll
    for (int m = 0; m < Fans; ++m) {
        const int b = f[m] * 16 + qb;
        const int* q = reinterpret_cast<const int*>(hq + b * 32);
        const float v = 0.f + ls1_once_dot<false>(c, q, hd[b]);
        const float p = 0.f + fn_gu_sum16_38(v + 0.f);
        if (!qb) partial[f[m] * 2048 + j] = p;
    }
}

template<bool Panel>
__global__ void q4_split_down83(const uint8_t* down, const unsigned long long* recs,
                                const int8_t* hq, const float* hd, float* partial) {
    unsigned lo, hi;
    ls1_once_rec(recs, lo, hi);
    if (blockIdx.y >= lo) return;
    ls1_once_rec(recs + 1 + blockIdx.y, lo, hi);
    const int id = int(lo & 0xffffu);
    const int cnt = int((lo >> 16) & 0xffu);
    const int j = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 4);
    const int qb = int(threadIdx.x) & 15;
    const ls1_blk32 c = Panel ? q4_panel129(down, (id * 2048 + j) * 16 + qb) :
        q4_load83(down + ls1_grouped_row(id, 2048, j, 272, 17, 2) + qb * 34);
    int f[4];
    ls1_once_fans(lo, hi, f);
    if (cnt == 1) q4_split_rows83<1>(c, hq, hd, qb, f, partial, j);
    else if (cnt == 2) q4_split_rows83<2>(c, hq, hd, qb, f, partial, j);
    else if (cnt == 3) q4_split_rows83<3>(c, hq, hd, qb, f, partial, j);
    else q4_split_rows83<4>(c, hq, hd, qb, f, partial, j);
}

// Identical slot order and float expression to q4_wide65_down.
__global__ void q4_sum83(const float* partial, const float* weights, float* y) {
    const int t = int(blockIdx.y);
    const int j = int(blockIdx.x) * 128 + int(threadIdx.x);
    float a = 0.f;
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        const int s = t * 8 + slot;
        const float w = weights[s];
        // A slot without an expert left its row unwritten.
        a += w * (w != 0.f ? partial[s * 2048 + j] : 0.f);
    }
    y[t * 2048 + j] = a;
}


// One CTA groups up to 256 slots across the old eight-row boundary.
// Each owner handles up to four occurrences, in original slot order.
// The worklist order is immaterial: both kernels scatter by original
// slot and q4_sum83 still reduces each row's eight slots in order.
template<bool SplitFans, unsigned Planes>
__global__ void q4_batch_plan128(const int* ids, int slots,
                                 unsigned long long* rec, float* ones, int* rc) {
    __shared__ unsigned masks[Planes][256];
    __shared__ unsigned count, small, large;
    const unsigned t = threadIdx.x;
    const unsigned lane = t & 31u;
    const unsigned plane = t >> 5;
    for (unsigned i = 0; i < Planes; ++i) {
        masks[i][t] = 0u;
        if (t + 32 * Planes < 256) masks[i][t + 32 * Planes] = 0u;
    }
    if (!t) {
        count = 0;
        if constexpr (SplitFans) small = large = 0;
    }
    if (t < 4 * Planes) ones[t] = 1.0f;
    __syncthreads();
    const bool live = t < unsigned(slots);
    unsigned id = live ? unsigned(ids[t]) : 0u;
    if (id >= 256) {
        atomicExch(rc, int(SUPERROC_FP4_ERR_ARG));
        id = 0;
    }
    const unsigned before = (1u << lane) - 1u;
    if (live) atomicOr(&masks[plane][id], 1u << lane);
    __syncthreads();
    unsigned rank = 0;
    for (unsigned i = 0; i < Planes; ++i) {
        const unsigned keep = i < plane ? ~0u : i == plane ? before : 0u;
        rank += __builtin_popcount(masks[i][id] & keep);
    }
    if (live && (rank & 3u) == 0u) {
        unsigned long long record = id;
        unsigned fans = 0;
        for (unsigned i = plane; i < Planes && fans < 4; ++i) {
            unsigned bits = masks[i][id] & (i == plane ? ~before : ~0u);
            while (bits && fans < 4) {
                const unsigned slot = 32 * i + __builtin_ctz(bits);
                record |= static_cast<unsigned long long>(slot) << (24 + 8 * fans);
                bits &= bits - 1;
                ++fans;
            }
        }
        record |= fans << 16;
        rec[1 + atomicAdd(&count, 1u)] = record;
        if constexpr (SplitFans) {
            // Small records keep the low-register gate kernel. Large records
            // consume one read for all three or four users of this expert.
            if (fans <= 2) rec[130 + atomicAdd(&small, 1u)] = record;
            else rec[259 + atomicAdd(&large, 1u)] = record;
        }
    }
    __syncthreads();
    if (!t) {
        rec[0] = count;
        if constexpr (SplitFans) {
            rec[129] = small;
            rec[258] = large;
        }
    }
}

template<bool Panel>
static int q4_batch_expert_impl129(
    const void* gate, const void* up, const void* down, const float* x,
    const int* ids, const float* weights, int rows, float* hidden,
    float* scratch, float* partial, hipStream_t stream) {
    if (!gate || !up || !down || !x || !ids || !weights || !hidden ||
        !scratch || !partial || rows < 9 || rows > (Panel ? 16 : 32) ||
        (Panel && ((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up) |
                    reinterpret_cast<uintptr_t>(down)) & 15u)) ||
        (reinterpret_cast<uintptr_t>(scratch) & 7u) ||
        (reinterpret_cast<uintptr_t>(down) & 3u)) return SUPERROC_FP4_ERR_ARG;
    // Preserve the existing per-stream device error word and capacity.
    const int set = superroc_fp4_slots_for_stream_at(stream, __func__, 2048, false);
    if (set < 0) return set;
    float* unused = nullptr;
    int* rc = nullptr;
    const int status = superroc_fp4_slots_grow_hsm(
        set, 64u * (512u + 2048u), stream, &unused, &rc);
    if (status != SUPERROC_FP4_OK) return status;
    // up_e has >=9*8*512 floats. Use [0,16) for ones,
    // [16,274) for the joint plan, [512,16896) for Q8 and
    // [16896,18944) for scales. Split mode needs 129+129+43 records
    // (at most floor(128/3) large records) in [18944,19546).
    // Each streamed projection finishes before the next quantization.
    static const int fan129 = [] {
        const char* v = ::superroc::core::GetEnv("SUPERROC_Q4_FAN129");
        return v && (v[0] == '1' || v[0] == '2') && !v[1] ? v[0] - '0' : 0;
    }();
    // Up to 24 rows use [0,24) for ones and [32,418) for records.
    // The 192 hidden rows need 98304 Q8 bytes and 3072 float scales.
    // End at 28160 floats, below 17*4096. Keep split plans at <=16.
    // Up to 32 rows need 257 records, [32,546), so the Q8 input moves to
    // [1024,33792) and its scales to [33792,37888), below 25*4096.
    const bool deep = rows > 16;
    const bool full = rows > 24;
    auto* rec = reinterpret_cast<unsigned long long*>(scratch + (deep ? 32 : fan129 == 2 ? 18944 : 16));
    auto* q = reinterpret_cast<int8_t*>(scratch + (full ? 1024 : 512));
    float* d = scratch + (full ? 33792 : deep ? 25088 : 16896);
    const unsigned slots = 8u * rows;
    const unsigned nb = rows * 64u;
    superroc_fp4_k_q8_1_quant<<<(nb + 255) / 256, 256, 0, stream>>>(x, q, d, nb);
    const auto* g = static_cast<const uint8_t*>(gate);
    const auto* u = static_cast<const uint8_t*>(up);
    if (deep) {
        if (full)
            q4_batch_plan128<false, 8><<<1, 256, 0, stream>>>(ids, slots, rec, scratch, rc);
        else
            q4_batch_plan128<false, 6><<<1, 192, 0, stream>>>(ids, slots, rec, scratch, rc);
        q4_once_gu65<2, false, Panel><<<dim3(64, slots), 128, 0, stream>>>(
            g, u, rec, q, d, hidden, 0.0f);
        static const int once = fprintf(stderr, "SUPERROC_Q4_PLAN192 rows=%d\n", rows);
        (void)once;
    } else if (fan129 == 2) {
        q4_batch_plan128<true, 4><<<1, 128, 0, stream>>>(ids, slots, rec, scratch, rc);
        q4_once_gu65<2, false, Panel><<<dim3(64, slots), 128, 0, stream>>>(
            g, u, rec + 129, q, d, hidden, 0.0f);
        q4_once_gu65<4, false, Panel><<<dim3(64, slots / 3), 128, 0, stream>>>(
            g, u, rec + 258, q, d, hidden, 0.0f);
    } else {
        q4_batch_plan128<false, 4><<<1, 128, 0, stream>>>(ids, slots, rec, scratch, rc);
        if (fan129 == 1)
            q4_once_gu65<4, false, Panel><<<dim3(64, slots), 128, 0, stream>>>(
                g, u, rec, q, d, hidden, 0.0f);
        else
            q4_once_gu65<2, false, Panel><<<dim3(64, slots), 128, 0, stream>>>(
                g, u, rec, q, d, hidden, 0.0f);
    }
    if (fan129) {
        static const int once = fprintf(stderr, "SUPERROC_Q4_FAN129 active mode=%d rows=%d\n",
                                        fan129, rows);
        (void)once;
    }
    const unsigned nh = slots * 16u;
    superroc_fp4_k_q8_1_quant<<<(nh + 255) / 256, 256, 0, stream>>>(hidden, q, d, nh);
    q4_split_down83<Panel><<<dim3(256, slots), 128, 0, stream>>>(
        static_cast<const uint8_t*>(down), rec, q, d, partial);
    // hidden has rows * 4096 floats and is dead after its quantization.
    q4_sum83<<<dim3(16, unsigned(rows)), 128, 0, stream>>>(partial, weights, hidden);
    return ls1_chk("Q4 batched expert verification");
}

extern "C" int superroc_fp4_q4_batch_expert128(
    const void* gate, const void* up, const void* down, const float* x,
    const int* ids, const float* weights, int rows, float* hidden,
    float* scratch, float* partial, hipStream_t stream) {
    return q4_batch_expert_impl129<false>(gate, up, down, x, ids, weights,
                                   rows, hidden, scratch, partial, stream);
}

extern "C" int superroc_fp4_q4_batch_panel129(
    const void* gate, const void* up, const void* down, const float* x,
    const int* ids, const float* weights, int rows, float* hidden,
    float* scratch, float* partial, hipStream_t stream) {
    return q4_batch_expert_impl129<true>(gate, up, down, x, ids, weights,
                                   rows, hidden, scratch, partial, stream);
}

static int ls1_variant_once() {
    static int v = -1;
    if (v < 0) {
        v = ls1_env_on("SUPERROC_MOE_READ_ONCE", 1);
    }
    return v;
}

// SUPERROC_MOE_ONCE_MIN_ROWS: the fewest token rows that take the read-once
// grouping (default 4). Both paths give every value equal, so only the
// speed of 2- and 3-row verify batches depends on it.
static int ls1_once_min_rows() {
    static int v = -1;
    if (v < 0) {
        const char * e = ::superroc::core::GetEnv("SUPERROC_MOE_ONCE_MIN_ROWS");
        const int parsed = (e != nullptr && e[0] >= '1' && e[0] <= '9' && e[1] == '\0') ? e[0] - '0' : 4;
        v = parsed;
    }
    return v;
}

// Quantise into the caller's buffers, for an activation that other quantisations come between.
extern "C" int superroc_fp4_quant_to(const float * x, int n_tokens, int k, int8_t * xq, float * xd,
                              hipStream_t stream) {
    if (x == nullptr || xq == nullptr || xd == nullptr) return SUPERROC_FP4_ERR_ARG;
    if (n_tokens < 1 || n_tokens > SUPERROC_FP4_LS1_MAX_M || k <= 0 || (k % 32) != 0) return SUPERROC_FP4_ERR_ARG;
    const int nb = n_tokens * k / 32;
    superroc_fp4_k_q8_1_quant<<<(nb + 255) / 256, 256, 0, stream>>>(x, xq, xd, nb);
    return ls1_chk("q8 quant to");
}

extern "C" int superroc_fp4_quant_tiles(const float * x, int m, int k, void * scratch,
                                        hipStream_t stream, const int8_t ** xq, const float ** xd) {
    if (!x || !scratch || !xq || !xd || m <= SUPERROC_FP4_LS1_MAX_M || m > SUPERROC_FP4_TILES_MAX_M ||
        k <= 0 || (k % 32) != 0 || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0) {
        return SUPERROC_FP4_ERR_ARG;
    }
    auto * q = static_cast<int8_t *>(scratch);
    auto * d = reinterpret_cast<float *>(q + (size_t) m * (size_t) k);
    const int nb = m * (k / 32);
    superroc_fp4_k_q8_1_quant<<<(nb + 255) / 256, 256, 0, stream>>>(x, q, d, nb);
    *xq = q;
    *xd = d;
    return ls1_chk("q8 quant tiles");
}

static int q4_wide65_mode() {
    static const int mode = [] {
        const char* v = ::superroc::core::GetEnv("SUPERROC_Q4_WIDE65");
        return v && v[0] >= '1' && v[0] <= '4' && !v[1] ? v[0] - '0' : 0;
    }();
    return mode;
}

extern "C" int superroc_fp5_once_supported(int n_tokens, int n_used, int n_expert, int k, int n_ff, int group) {
    return q4_wide65_mode() >= 2 && k == 2048 && n_ff == 512 && n_used == 8 && n_expert == 256 && group == 2 &&
           n_tokens >= 4 && n_tokens <= 8 && n_tokens >= ls1_once_min_rows() && ls1_variant_once();
}

static int ls1_expert_ffn_m_impl(int qtype, const void * gate, const void * up,
                                 const void * down, const float * x,
                                 const int * ids_d, const float * weights_d,
                                 int n_tokens, int n_used, int n_expert,
                                 int k, int n_ff, float limit, float * y,
                                 const int8_t * xq_ready, const float * xd_ready, int group,
                                 hipStream_t stream) {
    const size_t rb_k = superroc_fp4_row_bytes(qtype, k);
    const size_t rb_ff = superroc_fp4_row_bytes(qtype, n_ff);
    if (!gate || !up || !down || !x || !ids_d || !weights_d || !y) return SUPERROC_FP4_ERR_ARG;
    // The 5-bit blocks have the kernels of Qwen4's shape only.
    const bool five = qtype == SUPERROC_FP4_Q5_0_ROCMFP5 &&
        superroc_fp5_once_supported(n_tokens, n_used, n_expert, k, n_ff, group) != 0;
    if (qtype != SUPERROC_FP4_Q4_0_ROCMFP4 && qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST && !five) return SUPERROC_FP4_ERR_ARG;
    if (rb_k == 0 || rb_ff == 0) return SUPERROC_FP4_ERR_ARG;
    if (n_tokens < 1 || n_tokens > SUPERROC_FP4_LS1_MAX_M || n_used <= 0 || n_expert <= 0) return SUPERROC_FP4_ERR_ARG;
    if (k <= 0 || n_ff <= 0 || (k % 32) != 0 || (n_ff % 32) != 0) return SUPERROC_FP4_ERR_ARG;

    const int set = superroc_fp4_slots_for_stream_at(stream, __func__, (long) k, false);
    if (set < 0) return set;  // Refused: the caller declines, never waits.
    const int n_slots = n_tokens * n_used;
    const size_t nn = (size_t) n_slots * (size_t) n_ff;
    // Size to the decode max (m=8) for this n_used so a later wider verify
    // does not realloc pointers a captured graph still launches.
    const size_t nn_cap = (size_t) SUPERROC_FP4_LS1_MAX_M * (size_t) n_used * (size_t) n_ff;
    const int mode65 = q4_wide65_mode();
    const bool q465 = five || (mode65 && qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST &&
        k == 2048 && n_ff == 512 && n_used == 8 && n_expert == 256 &&
        group == 2 && rb_k == 1088 && rb_ff == 272 && n_tokens >= 4 && n_tokens <= 8);
    // Mode 3 at hidden 2560, ff 640, seven routed: the same gate/up cap and
    // eight-wave down, on the kernels that already take that row width.
    const bool wide2560 = mode65 == 3 && qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST &&
        k == 2560 && n_ff == 640 && n_used == 7 && n_expert == 512 &&
        group == 2 && rb_k == 1360 && rb_ff == 340 && n_tokens >= 4 && n_tokens <= 8;
    // Only WIDE65 mode 3 on the native Qwen4 shape may dispatch this path.
    // 1: aligned gate/up, 2: aligned split down, 3: both,
    // 4: aligned in-CTA down only, 5: aligned gate/up and in-CTA down.
    static const int request83 = [] {
        const char* v = ::superroc::core::GetEnv("SUPERROC_Q4_VERIFY83");
        return v && v[0] >= '1' && v[0] <= '5' && !v[1] ? v[0] - '0' : 0;
    }();
    const int mode83 = q465 && !five && mode65 == 3 &&
        !((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up) |
           reinterpret_cast<uintptr_t>(down)) & 3u) ? request83 : 0;
    // Keep the full hidden scratch available to peek tests. Reserve one
    // disjoint 64x2048 slice per stream set only for the split schedule.
    const size_t scratch83 = (mode83 & 2) ? nn_cap + 64u * 2048u :
                            (nn_cap > nn ? nn_cap : nn);
    float * moe_hs_m = nullptr;
    int * moe_rc_m = nullptr;
    int rc = superroc_fp4_slots_grow_hsm(set, scratch83, stream, &moe_hs_m, &moe_rc_m);
    if (rc != SUPERROC_FP4_OK) return rc;

    const int8_t * qs = xq_ready;
    const float * ds = xd_ready;
    if (qs == nullptr) {
        int8_t * q2 = nullptr;
        float * d2 = nullptr;
        rc = ls1_quant_m(x, n_tokens * k, stream, &q2, &d2);
        if (rc != SUPERROC_FP4_OK) return rc;
        qs = q2;
        ds = d2;
    }

    // Below four rows the slot walk is as fast: too few reads repeat to pay for the grouping.
    if (n_tokens >= ls1_once_min_rows() && n_slots <= SUPERROC_FP4_ONCE_MAX_SLOTS && n_expert <= SUPERROC_FP4_ONCE_MAX_EXPERTS &&
        n_used <= 16 && (n_ff % 64) == 0 && ls1_variant_once()) {
        unsigned long long * rec = nullptr;
        {
            std::lock_guard<std::mutex> lk(g_moe_batch_mu);
            MoeBatchBuffers & B = g_moe_batch[set];
            if (B.rec == nullptr &&
                hipMalloc((void **) &B.rec, (SUPERROC_FP4_ONCE_MAX_SLOTS + 1) * sizeof(unsigned long long)) != hipSuccess) {
                return SUPERROC_FP4_ERR_HIP;
            }
            rec = B.rec;
        }
        static const bool enable_plan33 = [] {
            const char* v = ::superroc::core::GetEnv("SUPERROC_FN_PLAN33");
            return v && strcmp(v, "1") == 0;
        }();
        if (q465) {
            launch_plan65(ids_d, n_slots, n_expert, rec, moe_rc_m, stream);
        } else if (wide2560) {
            launch_plan33(ids_d, n_slots, n_expert, rec, moe_rc_m, stream);
        } else if (enable_plan33 && qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST &&
            k == 2560 && n_ff == 640 && (n_used == 6 || n_used == 7 || (n_used == 8 && n_slots <= 64) || (n_used == 10 && n_slots <= 64)) && group == 2 &&
            n_expert > 0 && n_expert <= 1024 && n_tokens >= 4 && n_tokens <= 8) {
            launch_plan33(ids_d, n_slots, n_expert, rec, moe_rc_m, stream);
            static thread_local unsigned logged33 = 0;
            if (!(logged33 & (1u << n_tokens))) {
                fprintf(stderr, "SUPERROC_FN_PLAN33 rows=%d waves=%d\n",
                        n_tokens, n_slots <= 32 ? 1 : 2);
                logged33 |= 1u << n_tokens;
            }
        } else {
            superroc_fp4_k_moe_group_once<<<1, 128, 0, stream>>>(ids_d, n_slots, n_expert, rec, moe_rc_m);
        }
        if ((rc = ls1_chk("moe once group")) != SUPERROC_FP4_OK) return rc;
        const int recip = (65536 + n_used - 1) / n_used;
        static const bool enable_fn_gu = [] {
            const char* value = ::superroc::core::GetEnv("SUPERROC_FN_GU27");
            return value && strcmp(value, "1") == 0;
        }();
        int8_t* hq1 = nullptr;
        float* hd1 = nullptr;
        bool folded32 = false;
        static const bool expert32 = [] {
            const char* value = ::superroc::core::GetEnv("SUPERROC_FN_EXPERT32");
            return value && strcmp(value, "1") == 0;
        }();
        const bool eligible_gu = enable_fn_gu && k == 2560 && n_ff == 640 && rb_k == 1360 &&
            (n_used == 6 || n_used == 7 || n_used == 8 || n_used == 10) && group == 2 && n_tokens >= 4 && n_tokens <= 8 &&
            qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
        static const int gu35 = [] {
            const char* v = ::superroc::core::GetEnv("SUPERROC_FN_GU35");
            if (!v || !v[0] || v[1]) return 0;
            switch (v[0]) {
                case '1': return 1;
                case '2': return 2;
                case '4': return 4;
                case '8': return 8;
                default: return 0;
            }
        }();
        static const bool int35 = [] {
            const char* e = ::superroc::core::GetEnv("SUPERROC_FN_INT35");
            return e && (e[0] == '1' || e[0] == '2') && !e[1];
        }();
        if (eligible_gu && n_used == 7 && expert32 && xq_ready && xd_ready) {
            rc = superroc_fp4_slots_grow_q8m(set, static_cast<int>(nn), stream, &hq1, &hd1);
            if (rc != SUPERROC_FP4_OK) return rc;
            const size_t nx = static_cast<size_t>(n_tokens) * k;
            const size_t sx = nx / 32 * sizeof(float), sh = nn / 32 * sizeof(float);
            folded32 = fn_disjoint32(qs, nx, hq1, nn) && fn_disjoint32(qs, nx, hd1, sh) &&
                       fn_disjoint32(ds, sx, hq1, nn) && fn_disjoint32(ds, sx, hd1, sh);
        }
        if (q465 && mode65 >= 2) {
            const dim3 grid(64, static_cast<unsigned>(n_slots));
            if (five) {
                q4_once_gu65<2, false, false, true><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up),
                    rec, qs, ds, moe_hs_m, limit);
            } else if (mode83 & 1) {
                q4_once_gu65<2, true><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up),
                    rec, qs, ds, moe_hs_m, limit);
            } else if (mode65 == 4) {
                q4_once_gu65<4><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up),
                    rec, qs, ds, moe_hs_m, limit);
            } else {
                q4_once_gu65<2><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up),
                    rec, qs, ds, moe_hs_m, limit);
            }
        } else if (wide2560) {
            fn_once_gu38<2><<<dim3(80, static_cast<unsigned>(n_slots)), 128, 0, stream>>>(
                static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up),
                rec, qs, ds, moe_hs_m, limit);
        } else if (folded32) {
            fn_gu_quant32<<<dim3(20, static_cast<unsigned>(n_slots)), 512, 0, stream>>>(
                static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up),
                rec, qs, ds, moe_hs_m, limit, hq1, hd1);
            static thread_local unsigned seen = 0;
            if (!(seen & (1u << n_tokens))) {
                fprintf(stderr, "SUPERROC_FN_EXPERT32 rows=%d grouped gate/up + quant\n", n_tokens);
                seen |= 1u << n_tokens;
            }
        } else if (eligible_gu && gu35 && n_used == 7) {
            const dim3 grid(320 / gu35, n_slots);
            if (int35) {
              superroc_fp4_k_moe_gu_once<true, true, true><<<grid, 32 * gu35, 0, stream>>>(
                  qtype, (const uint8_t*)gate, (const uint8_t*)up, rb_k, rec, qs, ds, moe_hs_m,
                  limit, n_used, recip, n_ff, k, group);
            } else {
              superroc_fp4_k_moe_gu_once<true, true><<<grid, 32 * gu35, 0, stream>>>(
                  qtype, (const uint8_t*)gate, (const uint8_t*)up, rb_k, rec, qs, ds, moe_hs_m,
                  limit, n_used, recip, n_ff, k, group);
            }
            static thread_local unsigned seen35 = 0;
            if (!(seen35 & (1u << n_tokens))) {
                fprintf(stderr, "SUPERROC_FN_GU35 rows=%d waves=%d paired tail\n",
                        n_tokens, gu35);
                seen35 |= 1u << n_tokens;
            }
        } else if (eligible_gu) {
            static const int wide38 = [] {
                const char* e = ::superroc::core::GetEnv("SUPERROC_FN_WIDE38");
                return e && (e[0] == '1' || e[0] == '2') && !e[1] ? e[0] - '0' : 0;
            }();
            if (wide38 && !int35) {
                const dim3 grid(80, n_slots);
                const auto* g = static_cast<const uint8_t*>(gate);
                const auto* u = static_cast<const uint8_t*>(up);
                if (wide38 == 1 && n_used == 10) {
                    fn_once_gu38<4, 10><<<grid, 128, 0, stream>>>(g, u, rec, qs, ds, moe_hs_m, limit);
                } else if (wide38 == 1 && n_used == 8) {
                    fn_once_gu38<4, 8><<<grid, 128, 0, stream>>>(g, u, rec, qs, ds, moe_hs_m, limit);
                } else if (wide38 == 1 && n_used == 6) {
                    fn_once_gu38<4, 6><<<grid, 128, 0, stream>>>(g, u, rec, qs, ds, moe_hs_m, limit);
                } else if (wide38 == 1) {
                    fn_once_gu38<4><<<grid, 128, 0, stream>>>(g, u, rec, qs, ds, moe_hs_m, limit);
                } else if (n_used == 10) {
                    fn_once_gu38<2, 10><<<grid, 128, 0, stream>>>(g, u, rec, qs, ds, moe_hs_m, limit);
                } else if (n_used == 8) {
                    fn_once_gu38<2, 8><<<grid, 128, 0, stream>>>(g, u, rec, qs, ds, moe_hs_m, limit);
                } else if (n_used == 6) {
                    fn_once_gu38<2, 6><<<grid, 128, 0, stream>>>(g, u, rec, qs, ds, moe_hs_m, limit);
                } else {
                    fn_once_gu38<2><<<grid, 128, 0, stream>>>(g, u, rec, qs, ds, moe_hs_m, limit);
                }
                static thread_local unsigned seen38 = 0;
                if (!(seen38 & (1u << n_tokens))) {
                    fprintf(stderr, "SUPERROC_FN_WIDE38 rows=%d mode=%d\n", n_tokens, wide38);
                    seen38 |= 1u << n_tokens;
                }
            } else if (n_used != 7) {
              // The specialized gate/up below is seven-slot only.
              superroc_fp4_k_moe_gu_once<false><<<dim3((unsigned) (n_ff >> 1), (unsigned) n_slots), 32, 0, stream>>>(
                  qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k, rec, qs, ds, moe_hs_m, limit, n_used,
                  recip, n_ff, k, group);
            } else if (int35) {
              superroc_fp4_k_moe_gu_once<true, false, true><<<dim3((unsigned) (n_ff >> 1), (unsigned) n_slots), 32, 0, stream>>>(
                  qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k, rec, qs, ds, moe_hs_m, limit, n_used,
                  recip, n_ff, k, group);
            } else {
              superroc_fp4_k_moe_gu_once<true><<<dim3((unsigned) (n_ff >> 1), (unsigned) n_slots), 32, 0, stream>>>(
                  qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k, rec, qs, ds, moe_hs_m, limit, n_used,
                  recip, n_ff, k, group);
            }
            static const bool logged = [] {
                fprintf(stderr, "SUPERROC_FN_GU27 1 (grouped Flash Next gate/up)\n");
                return true;
            }();
            (void)logged;
        } else {
            superroc_fp4_k_moe_gu_once<false><<<dim3((unsigned) (n_ff >> 1), (unsigned) n_slots), 32, 0, stream>>>(
                qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k, rec, qs, ds, moe_hs_m, limit, n_used,
                recip, n_ff, k, group);
        }
        if ((rc = ls1_chk("moe once gate/up")) != SUPERROC_FP4_OK) return rc;
        if (int35 && eligible_gu && !folded32) {
            static thread_local unsigned seen = 0;
            if (!(seen & (1u << n_tokens))) {
                fprintf(stderr, "SUPERROC_FN_INT35 wide gate rows=%d\n", n_tokens);
                seen |= 1u << n_tokens;
            }
        }
        if (!folded32) {
            rc = ls1_quant_m(moe_hs_m, (int) nn, stream, &hq1, &hd1);
            if (rc != SUPERROC_FP4_OK) return rc;
        }
        if (q465) {
            const int waves = mode65 == 3 ? 8 : 4;
            if (five) {
                q4_wide65_down<false, true><<<1024, 32 * waves, 0, stream>>>(
                    static_cast<const uint8_t*>(down), rec, weights_d, hq1, hd1, y, n_tokens);
            } else if (mode83 & 2) {
                float* partial = moe_hs_m + nn_cap;
                q4_split_down83<false><<<dim3(256, static_cast<unsigned>(n_slots)), 128, 0, stream>>>(
                    static_cast<const uint8_t*>(down), rec, hq1, hd1, partial);
                if ((rc = ls1_chk("Qwen4 split83 down")) != SUPERROC_FP4_OK) return rc;
                q4_sum83<<<dim3(16, static_cast<unsigned>(n_tokens)), 128, 0, stream>>>(
                    partial, weights_d, y);
            } else if (mode83 & 4) {
                q4_wide65_down<true><<<1024, 32 * waves, 0, stream>>>(
                    static_cast<const uint8_t*>(down), rec, weights_d, hq1, hd1, y, n_tokens);
            } else {
                q4_wide65_down<false><<<1024, 32 * waves, 0, stream>>>(
                    static_cast<const uint8_t*>(down), rec, weights_d, hq1, hd1, y, n_tokens);
            }
            if (mode83) {
                static thread_local unsigned seen83 = 0;
                if (!(seen83 & (1u << n_tokens))) {
                    fprintf(stderr, "SUPERROC_Q4_VERIFY83 rows=%d mode=%d\n", n_tokens, mode83);
                    seen83 |= 1u << n_tokens;
                }
            }
            static thread_local unsigned seen65 = 0;
            if (!(seen65 & (1u << n_tokens))) {
                fprintf(stderr, "SUPERROC_Q4_WIDE65 rows=%d mode=%d waves=%d\n", n_tokens, mode65, waves);
                seen65 |= 1u << n_tokens;
            }
            return ls1_chk("Qwen4 wide65 down");
        }
        if (wide2560) {
            fn_wide34_down<false><<<1280, 32 * 8, 0, stream>>>(
                static_cast<const uint8_t*>(down), rec, weights_d, hq1, hd1, y, n_tokens);
            if ((rc = ls1_chk("wide65 down")) != SUPERROC_FP4_OK) return rc;
            static thread_local unsigned seen2560 = 0;
            if (!(seen2560 & (1u << n_tokens))) {
                fprintf(stderr, "SUPERROC_Q4_WIDE65 rows=%d mode=3 waves=8 k=2560\n", n_tokens);
                seen2560 |= 1u << n_tokens;
            }
            return SUPERROC_FP4_OK;
        }
        static const bool use_token_lanes = [] {
            const char * value = ::superroc::core::GetEnv("SUPERROC_FN_DOWN_LANES");
            return value != nullptr && strcmp(value, "1") == 0;
        }();
        static const bool enable_fn_lanes = [] {
            const char* value = ::superroc::core::GetEnv("SUPERROC_FN_DOWN27");
            return value && strcmp(value, "1") == 0;
        }();
        const bool fn_lanes = enable_fn_lanes && k == 2560 && n_ff == 640 &&
            (n_used == 6 || n_used == 7 || n_used == 8 || n_used == 10) && group == 2 && n_tokens >= 4 && n_tokens <= 8 &&
            qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
        static const int waves34 = [] {
            const char* v = ::superroc::core::GetEnv("SUPERROC_FN_WIDE34");
            if (!v || !v[0] || v[1]) return 0;
            switch (v[0]) {
                case '1': return 4;
                case '2': return 2;
                case '3': return 1;
                case '4': return 8;
                default: return 0;
            }
        }();
        if (fn_lanes && waves34 && rb_ff == 340) {
            if (int35) {
              if (n_used == 10) {
                fn_wide34_down<true, 10><<<1280, 32 * waves34, 0, stream>>>(
                    static_cast<const uint8_t*>(down), rec, weights_d, hq1, hd1, y, n_tokens);
              } else if (n_used == 8) {
                fn_wide34_down<true, 8><<<1280, 32 * waves34, 0, stream>>>(
                    static_cast<const uint8_t*>(down), rec, weights_d, hq1, hd1, y, n_tokens);
              } else if (n_used == 6) {
                fn_wide34_down<true, 6><<<1280, 32 * waves34, 0, stream>>>(
                    static_cast<const uint8_t*>(down), rec, weights_d, hq1, hd1, y, n_tokens);
              } else {
                fn_wide34_down<true><<<1280, 32 * waves34, 0, stream>>>(
                    static_cast<const uint8_t*>(down), rec, weights_d, hq1, hd1, y, n_tokens);
              }
            } else {
              if (n_used == 10) {
                fn_wide34_down<false, 10><<<1280, 32 * waves34, 0, stream>>>(
                    static_cast<const uint8_t*>(down), rec, weights_d, hq1, hd1, y, n_tokens);
              } else if (n_used == 8) {
                fn_wide34_down<false, 8><<<1280, 32 * waves34, 0, stream>>>(
                    static_cast<const uint8_t*>(down), rec, weights_d, hq1, hd1, y, n_tokens);
              } else if (n_used == 6) {
                fn_wide34_down<false, 6><<<1280, 32 * waves34, 0, stream>>>(
                    static_cast<const uint8_t*>(down), rec, weights_d, hq1, hd1, y, n_tokens);
              } else {
                fn_wide34_down<false><<<1280, 32 * waves34, 0, stream>>>(
                    static_cast<const uint8_t*>(down), rec, weights_d, hq1, hd1, y, n_tokens);
              }
            }
            if ((rc = ls1_chk("Flash Next parallel down")) != SUPERROC_FP4_OK) return rc;
            static thread_local unsigned seen = 0;
            if (!(seen & (1u << n_tokens))) {
                if (int35) fprintf(stderr, "SUPERROC_FN_INT35 wide down rows=%d\n", n_tokens);
                fprintf(stderr, "SUPERROC_FN_WIDE34 rows=%d waves=%d DOWN27\n", n_tokens, waves34);
                seen |= 1u << n_tokens;
            }
            return SUPERROC_FP4_OK;
        }
        if (fn_lanes || (use_token_lanes && k == 2048 && n_ff == 512 && n_expert == 256 &&
            n_used == 8 && n_tokens >= 4 && n_tokens <= 8)) {
            superroc_fp4_k_moe_down_once<true><<<(unsigned) ((k + 1) >> 1), 32, 0, stream>>>(
                qtype, (const uint8_t *) down, rb_ff, rec, weights_d, hq1, hd1, y, n_used, k, n_ff, n_tokens, group);
            if ((rc = ls1_chk("moe once down lanes")) != SUPERROC_FP4_OK) return rc;
            static const bool logged = [n_tokens,fn_lanes] {
                if (fn_lanes) fprintf(stderr, "SUPERROC_FN_DOWN27 1 (grouped Flash Next down, rows=%d)\n", n_tokens);
                else fprintf(stderr, "SUPERROC_FN_DOWN_LANES 1 (grouped Qwen4 down, rows=%d)\n", n_tokens);
                return true;
            }();
            (void) logged;
            return SUPERROC_FP4_OK;
        }
        superroc_fp4_k_moe_down_once<false><<<(unsigned) ((k + 1) >> 1), 32, 0, stream>>>(
            qtype, (const uint8_t *) down, rb_ff, rec, weights_d, hq1, hd1, y, n_used, k, n_ff, n_tokens, group);
        return ls1_chk("moe once down");
    }
    superroc_fp4_k_moe_gu_m<<<(unsigned) (n_ff * n_slots), 64, 0, stream>>>(qtype, (const uint8_t *) gate,
                                                     (const uint8_t *) up, rb_k,
                                                     qs, ds, ids_d,
                                                     moe_hs_m, limit,
                                                     n_used, n_expert, k, n_ff, n_slots,
                                                     moe_rc_m, group);
    if ((rc = ls1_chk("moe m gate/up")) != SUPERROC_FP4_OK) return rc;

    int8_t * hq = nullptr;
    float * hd = nullptr;
    rc = ls1_quant_m(moe_hs_m, (int) nn, stream, &hq, &hd);
    if (rc != SUPERROC_FP4_OK) return rc;

    superroc_fp4_k_moe_down_m<<<(unsigned) ((k + 1) >> 1), 32, 0, stream>>>(qtype, (const uint8_t *) down, rb_ff,
                                       ids_d, weights_d, hq, hd, y,
                                       n_used, n_expert, k, n_ff, n_tokens,
                                       moe_rc_m, group);
    return ls1_chk("moe m down");
}

extern "C" int superroc_fp4_expert_ffn_m(int qtype, const void * gate, const void * up,
                                 const void * down, const float * x,
                                 const int * ids_d, const float * weights_d,
                                 int n_tokens, int n_used, int n_expert,
                                 int k, int n_ff, float limit, float * y,
                                 hipStream_t stream) {
    return ls1_expert_ffn_m_impl(qtype, gate, up, down, x, ids_d, weights_d, n_tokens, n_used, n_expert,
                                 k, n_ff, limit, y, nullptr, nullptr, 1, stream);
}

extern "C" int superroc_fp4_expert_ffn_m_preq(int qtype, const void * gate, const void * up,
                                      const void * down, const float * x,
                                      const int * ids_d, const float * weights_d,
                                      int n_tokens, int n_used, int n_expert,
                                      int k, int n_ff, float limit, float * y,
                                      const int8_t * xq, const float * xd,
                                      hipStream_t stream) {
    return ls1_expert_ffn_m_impl(qtype, gate, up, down, x, ids_d, weights_d, n_tokens, n_used, n_expert,
                                 k, n_ff, limit, y, xq, xd, 1, stream);
}

extern "C" int superroc_fp4_expert_ffn_grouped(int qtype, const void * gate, const void * up,
                                       const void * down, const float * x,
                                       const int * ids_d, const float * weights_d,
                                       int n_tokens, int n_used, int n_expert,
                                       int k, int n_ff, float limit, float * y,
                                       const int8_t * xq, const float * xd, int group,
                                       hipStream_t stream) {
    return ls1_expert_ffn_m_impl(qtype, gate, up, down, x, ids_d, weights_d, n_tokens, n_used, n_expert,
                                 k, n_ff, limit, y, xq, xd, group, stream);
}

// One row group per block: [row][block] to [block][row] through group memory, in place.
enum { SUPERROC_FP4_GROUP_LDS_BYTES = 32 * 1024 };

__global__ void superroc_fp4_k_group_rows(uint8_t * w, size_t group_bytes, int nb, int tsz, int group) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[SUPERROC_FP4_GROUP_LDS_BYTES];
    uint8_t * g = w + (size_t) blockIdx.x * group_bytes;
    const int n = nb * group;
    const int step = (int) blockDim.x;
    for (int e = (int) threadIdx.x; e < n; e += step) {
        const int r = e / nb;
        const int b = e - r * nb;
        const uint8_t * from = g + (size_t) e * (size_t) tsz;
        uint8_t * to = lds + (b * group + r) * tsz;
        uint4 codes;
        __builtin_memcpy(&codes, from, 16);
        __builtin_memcpy(to, &codes, 16);
        to[16] = from[16];
        if (tsz >= 18) {
            to[17] = from[17];
        }
        if (tsz == 21) {
            to[18] = from[18];
            to[19] = from[19];
            to[20] = from[20];
        }
    }
    __syncthreads();
    for (int e = (int) threadIdx.x; e < n; e += step) {
        const uint8_t * from = lds + e * tsz;
        uint8_t * to = g + (size_t) e * (size_t) tsz;
        uint4 codes;
        __builtin_memcpy(&codes, from, 16);
        __builtin_memcpy(to, &codes, 16);
        to[16] = from[16];
        if (tsz >= 18) {
            to[17] = from[17];
        }
        if (tsz == 21) {
            to[18] = from[18];
            to[19] = from[19];
            to[20] = from[20];
        }
    }
}

extern "C" int superroc_fp4_group_rows(void * w, int qtype, size_t rows, int cols, int group,
                                   hipStream_t stream) {
    if (w == nullptr || (qtype != SUPERROC_FP4_Q4_0_ROCMFP4 && qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST &&
                         qtype != SUPERROC_FP4_Q5_0_ROCMFP5)) {
        return SUPERROC_FP4_ERR_ARG;
    }
    if (group < 2 || (group & (group - 1)) != 0 || cols <= 0 || (cols % 32) != 0 ||
        rows == 0 || rows % (size_t) group != 0) {
        return SUPERROC_FP4_ERR_ARG;
    }
    const int tsz = superroc_fp4_type_size(qtype);
    const int nb = cols / 32;
    const size_t group_bytes = (size_t) group * (size_t) nb * (size_t) tsz;
    if (group_bytes > SUPERROC_FP4_GROUP_LDS_BYTES) {
        return SUPERROC_FP4_ERR_ARG;
    }
    superroc_fp4_k_group_rows<<<(unsigned) (rows / (size_t) group), 64, 0, stream>>>(
        (uint8_t *) w, group_bytes, nb, tsz, group);
    return ls1_chk("group rows");
}

// n_tokens == 1 and n_used != 1 stay on superroc_fp4_expert_ffn_m, so Step's
// single-token expert and the routed verify (n_used = 8) do not change.
extern "C" int superroc_fp4_expert_ffn_shared_m(int qtype, const void * gate, const void * up,
                                        const void * down, const float * x,
                                        const int * ids_d, const float * weights_d,
                                        int n_tokens, int n_used, int n_expert,
                                        int k, int n_ff, float limit, float * y,
                                        hipStream_t stream) {
    if (n_used != 1 || n_tokens <= 1) {
        return superroc_fp4_expert_ffn_m(qtype, gate, up, down, x, ids_d, weights_d,
                                 n_tokens, n_used, n_expert, k, n_ff, limit, y, stream);
    }
    const size_t rb_k = superroc_fp4_row_bytes(qtype, k);
    const size_t rb_ff = superroc_fp4_row_bytes(qtype, n_ff);
    if (!gate || !up || !down || !x || !ids_d || !weights_d || !y) return SUPERROC_FP4_ERR_ARG;
    if (qtype != SUPERROC_FP4_Q4_0_ROCMFP4 && qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST) return SUPERROC_FP4_ERR_ARG;
    if (rb_k == 0 || rb_ff == 0) return SUPERROC_FP4_ERR_ARG;
    if (n_tokens > SUPERROC_FP4_LS1_MAX_M || n_expert <= 0) return SUPERROC_FP4_ERR_ARG;
    if (k <= 0 || n_ff <= 0 || (k % 32) != 0 || (n_ff % 32) != 0) return SUPERROC_FP4_ERR_ARG;

    const int set = superroc_fp4_slots_for_stream_at(stream, __func__, (long) k, false);
    if (set < 0) return set;  // Refused: the caller declines, never waits.
    const size_t nn = (size_t) n_tokens * (size_t) n_ff;
    const size_t nn_cap = (size_t) SUPERROC_FP4_LS1_MAX_M * (size_t) n_ff;
    float * moe_hs_m = nullptr;
    int * moe_rc_m = nullptr;
    int rc = superroc_fp4_slots_grow_hsm(set, nn_cap > nn ? nn_cap : nn, stream, &moe_hs_m, &moe_rc_m);
    if (rc != SUPERROC_FP4_OK) return rc;

    int8_t * qs = nullptr;
    float * ds = nullptr;
    rc = ls1_quant_m(x, n_tokens * k, stream, &qs, &ds);
    if (rc != SUPERROC_FP4_OK) return rc;

    superroc_fp4_k_moe_gu_one_m<<<(unsigned) n_ff, 64, 0, stream>>>(
        qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k,
        qs, ds, ids_d, moe_hs_m, limit, n_expert, k, n_ff, n_tokens,
        moe_rc_m);
    if ((rc = ls1_chk("shared m gate/up")) != SUPERROC_FP4_OK) return rc;

    int8_t * hq = nullptr;
    float * hd = nullptr;
    rc = ls1_quant_m(moe_hs_m, (int) nn, stream, &hq, &hd);
    if (rc != SUPERROC_FP4_OK) return rc;

    superroc_fp4_k_moe_down_one_m<<<(unsigned) k, 64, 0, stream>>>(
        qtype, (const uint8_t *) down, rb_ff, ids_d, weights_d, hq, hd, y,
        n_expert, k, n_ff, n_tokens, moe_rc_m);
    return ls1_chk("shared m down");
}

// Read the small-m path's status word and clear it. Blocking; one call per verify batch.
// Variant 1 of the grouped down projection. hs is already quantised into the MoE slot.
// The FULL grouped expert FFN with the warp-per-row down kernel, so the A/B in
// the test compares like with like: the previous version of that benchmark timed
// superroc_fp4_expert_ffn_dev (gate + up + quantise + down) against the down kernel
// alone and reported 0.26x, which is a comparison of three stages with one.
extern "C" int superroc_fp4_expert_ffn_dev_tuned(int qtype, const void * gate, const void * up,
                                         const void * down, const float * x,
                                         const int * ids_d, const float * weights_d,
                                         int n_used, int n_expert, int k, int n_ff,
                                         float limit, float * y, int block,
                                         hipStream_t stream) {
    const size_t rb_k = superroc_fp4_row_bytes(qtype, k);
    const size_t rb_ff = superroc_fp4_row_bytes(qtype, n_ff);
    if (!gate || !up || !down || !x || !ids_d || !weights_d || !y) return SUPERROC_FP4_ERR_ARG;
    if (qtype != SUPERROC_FP4_Q4_0_ROCMFP4 && qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST) return SUPERROC_FP4_ERR_ARG;
    if (rb_k == 0 || rb_ff == 0) return SUPERROC_FP4_ERR_ARG;
    if (n_used <= 0 || n_expert <= 0 || k <= 0 || n_ff <= 0) return SUPERROC_FP4_ERR_ARG;
    if ((k % 32) != 0 || (n_ff % 32) != 0 || block < 32) return SUPERROC_FP4_ERR_ARG;

    const int set = superroc_fp4_slots_for_stream_at(stream, __func__, (long) k, false);
    if (set < 0) return set;  // Refused: the caller declines, never waits.
    const size_t nn = (size_t) n_used * (size_t) n_ff;
    float * moe_hs = nullptr;
    int * moe_rc = nullptr;
    int rc = superroc_fp4_slots_grow_hs(set, nn, stream, &moe_hs, &moe_rc);
    if (rc != SUPERROC_FP4_OK) return rc;
    rc = superroc_fp4_quant_q8(x, k, SUPERROC_FP4_LS1_SLOT_FFN_X, stream);
    if (rc != SUPERROC_FP4_OK) return rc;
    int8_t * xq = nullptr;
    float * xd = nullptr;
    if (superroc_fp4_slots_get_q8(set, SUPERROC_FP4_LS1_SLOT_FFN_X, k, &xq, &xd) != SUPERROC_FP4_OK) {
        return SUPERROC_FP4_ERR_HIP;
    }

    // One CTA per (slot, row): the kernel takes its slot from blockIdx / n_ff, so the
    // grid is exactly n_ff * n_used (n_ff need not be a multiple of 64).
    superroc_fp4_k_moe_gate_up_swiglu<<<(unsigned) n_ff * (unsigned) n_used, 64, 0, stream>>>(
        qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k,
        ids_d, xq, xd, moe_hs, limit, n_ff, n_expert, k, moe_rc);
    if ((rc = ls1_chk("moe gate/up")) != SUPERROC_FP4_OK) return rc;
    rc = superroc_fp4_quant_q8(moe_hs, (int) nn, SUPERROC_FP4_LS1_SLOT_MOE_H, stream);
    if (rc != SUPERROC_FP4_OK) return rc;
    int8_t * hq = nullptr;
    float * hd = nullptr;
    if (superroc_fp4_slots_get_q8(set, SUPERROC_FP4_LS1_SLOT_MOE_H, (int) nn, &hq, &hd) != SUPERROC_FP4_OK) {
        return SUPERROC_FP4_ERR_HIP;
    }
    const int nwarps = block >> 5;
    superroc_fp4_k_moe_down_weighted_rows<<<ls1_gemv_blocks(k, nwarps), block, 0, stream>>>(
        qtype, (const uint8_t *) down, rb_ff, ids_d, weights_d,
        hq, hd, y, n_used, n_expert, k, n_ff,
        1 << 20, moe_rc);
    return ls1_chk("moe down rows tuned");
}

extern "C" int superroc_fp4_expert_ffn_dev_rows(int qtype, const void * down,
                                         const int * ids_d, const float * weights_d,
                                         int n_used, int n_expert, int k, int n_ff,
                                         float * y, int block, hipStream_t stream) {
    const size_t rb_ff = superroc_fp4_row_bytes(qtype, n_ff);
    if (!down || !ids_d || !weights_d || !y || rb_ff == 0 || block < 32) return SUPERROC_FP4_ERR_ARG;
    const int set = superroc_fp4_slots_for_stream_at(stream, __func__, (long) k, false);
    if (set < 0) return set;  // Refused: the caller declines, never waits.
    int8_t * hq = nullptr;
    float * hd = nullptr;
    int * moe_rc = nullptr;
    {
        SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
        std::lock_guard<std::mutex> lk(mgr.mu);
        SuperROCFp4SlotSet & S = mgr.sets[(size_t) set];
        if (S.qs[SUPERROC_FP4_LS1_SLOT_MOE_H] == nullptr || S.moe_rc == nullptr) {
            return SUPERROC_FP4_ERR_ARG;
        }
        hq = S.qs[SUPERROC_FP4_LS1_SLOT_MOE_H];
        hd = S.ds[SUPERROC_FP4_LS1_SLOT_MOE_H];
        moe_rc = S.moe_rc;
    }
    const int nwarps = block >> 5;
    superroc_fp4_k_moe_down_weighted_rows<<<ls1_gemv_blocks(k, nwarps), block, 0, stream>>>(
        qtype, (const uint8_t *) down, rb_ff, ids_d, weights_d,
        hq, hd, y, n_used, n_expert, k, n_ff,
        1 << 20, moe_rc);
    return ls1_chk("moe down rows");
}

extern "C" int superroc_fp4_expert_ffn_m_check_set(int set);
extern "C" int superroc_fp4_expert_ffn_m_check_set_on_stream(int set, hipStream_t stream) {
    if (stream == nullptr) return SUPERROC_FP4_ERR_ARG;
    if (hipStreamSynchronize(stream) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
    return superroc_fp4_expert_ffn_m_check_set(set);
}

extern "C" int superroc_fp4_expert_ffn_m_check_set(int set) {
    int * rc_d = nullptr;
    {
        SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
        std::lock_guard<std::mutex> lk(mgr.mu);
        if (set < 0 || (size_t) set >= mgr.sets.size()) return SUPERROC_FP4_ERR_ARG;
        rc_d = mgr.sets[(size_t) set].moe_rc_m;
    }
    if (rc_d == nullptr) return SUPERROC_FP4_OK;
    int rc = SUPERROC_FP4_OK;
    if (hipMemcpy(&rc, rc_d, sizeof(int), hipMemcpyDeviceToHost) != hipSuccess) {
        return SUPERROC_FP4_ERR_HIP;
    }
    if (hipMemset(rc_d, 0, sizeof(int)) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
    return rc;
}

extern "C" int superroc_fp4_expert_ffn_m_check(void) {
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    int n = 0;
    {
        std::lock_guard<std::mutex> lk(mgr.mu);
        n = (int) mgr.sets.size();
    }
    int rc = SUPERROC_FP4_OK;
    for (int s = 0; s < n; ++s) {
        const int r = superroc_fp4_expert_ffn_m_check_set(s);
        if (r != SUPERROC_FP4_OK && rc == SUPERROC_FP4_OK) {
            rc = r;
        }
    }
    return rc;
}

// Test-only: the small-m path's hs scratch.
extern "C" int superroc_fp4_moe_hs_m_peek_set(int set, float * out, int n) {
    float * hs = nullptr;
    {
        SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
        std::lock_guard<std::mutex> lk(mgr.mu);
        if (set < 0 || (size_t) set >= mgr.sets.size()) return -1;
        hs = mgr.sets[(size_t) set].moe_hs_m;
    }
    if (hs == nullptr || n <= 0) return -1;
    return hipMemcpy(out, hs, (size_t) n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess ? 0 : -1;
}

extern "C" int superroc_fp4_moe_hs_m_peek(float * out, int n) {
    return superroc_fp4_moe_hs_m_peek_set(0, out, n);
}

// Small-m verify GEMV. m = 2..32 columns, one load of each weight
// block, then the m=1 dot (ls1_dot_fp4_blk32_q8) and the same 64-thread
// ls1_block_sum. Launch geometry matches superroc_fp4_gemv_fp4_q8: one CTA per row
// at n <= 8192, otherwise the 2048-wide grid stride. Does not allocate.
// The verify pair lives in the slot sets (one per stream).
extern "C" int superroc_fp4_verify_m_reserve(int total) {
    if (total <= 0 || (total % 32) != 0) return SUPERROC_FP4_ERR_ARG;
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    std::lock_guard<std::mutex> lk(mgr.mu);
    bool grew = false;
    for (size_t i = 0; i < mgr.sets.size(); ++i) {
        SuperROCFp4SlotSet & S = mgr.sets[i];
        if (S.qv_cap >= total && S.qv != nullptr && S.dv != nullptr) continue;
        grew = true;
    }
    if (!grew) return SUPERROC_FP4_OK;
    // Reserve takes no stream; drain the device before freeing, so no queued
    // kernel still reads a pair we replace. Load-time only in serve.
    if (hipDeviceSynchronize() != hipSuccess) return SUPERROC_FP4_ERR_HIP;
    for (size_t i = 0; i < mgr.sets.size(); ++i) {
        SuperROCFp4SlotSet & S = mgr.sets[i];
        if (S.qv_cap >= total && S.qv != nullptr && S.dv != nullptr) continue;
        int8_t * qs = nullptr;
        float * ds = nullptr;
        if (superroc_fp4_slots_malloc((void **) &qs, (size_t) total + SUPERROC_FP4_TAIL_PAD) != SUPERROC_FP4_OK) {
            return SUPERROC_FP4_ERR_HIP;
        }
        if (superroc_fp4_slots_malloc((void **) &ds,
                                  (size_t) (total / 32) * sizeof(float) + SUPERROC_FP4_TAIL_PAD) != SUPERROC_FP4_OK) {
            (void) hipFree(qs);
            return SUPERROC_FP4_ERR_HIP;
        }
        // Commit the new pair first: a failed free of the old one then loses memory,
        // never leaves the set pointing at a freed buffer.
        int8_t * const old_q = S.qv;
        float * const old_d = S.dv;
        S.qv = qs;
        S.dv = ds;
        S.qv_cap = total;
        S.vq_x = nullptr;
        S.vq_m = 0;
        S.vq_k = 0;
        if (old_q) (void) hipFree(old_q);
        if (old_d) (void) hipFree(old_d);
    }
    return SUPERROC_FP4_OK;
}

// One wave per group, no LDS and no barrier, two rows per group. Every row keeps the m = 1
// arithmetic of the 64-thread form exactly: ascending qb per thread, ls1_dot_blk32 per block, the
// same two 32-lane trees and the same sum of the two. The wave plays both waves of that group: at
// step c it holds qb = lane + 32c, and thread qb mod 64 is lane + 32(c & 1), so even and odd steps
// keep their own accumulators and their own trees.
//
// Why not a barrier per value: __syncthreads also runs buffer_gl0_inv, which drops every line this
// CU holds in L0, for every wave on the CU, and a reduction took two of them per row and column.
// Each one made the next wave read its activations from further away, so the cost of a verify row
// added to the cost of the weights instead of overlapping it. Without them the verify pass stays
// within a few percent of the memory limit from 2 rows to 8. Odd n ends in a predicated tail pair.
template <int M>
__global__ void superroc_fp4_k_gemv_verify_mt(int qtype, const uint8_t * W, size_t row_bytes,
                                          const int8_t * xq, const float * xd,
                                          float * y, int k, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k >> 5;
    const int lane = (int) threadIdx.x;
    float even0[M];
    float even1[M];
    float odd0[M];
    float odd1[M];
    // Up to six columns a full pair takes its own loop with has1 known at compile time: no branch
    // per block, about 3 % of a whole pass. At seven and eight that copy of the walk runs out of
    // registers and costs 28 %, so those widths share one loop.
    const int npair = M <= 6 ? (n >> 1) : ((n + 1) >> 1);
    for (int pair = (int) blockIdx.x; pair < npair; pair += (int) gridDim.x) {
        const int row0 = pair << 1;
        const int row1 = row0 + 1;
#pragma unroll
        for (int t = 0; t < M; ++t) {
            even0[t] = 0.f;
            even1[t] = 0.f;
            odd0[t] = 0.f;
            odd1[t] = 0.f;
        }
        const uint8_t * w0 = W + (size_t) row0 * row_bytes;
        if constexpr (M <= 6) {
            ls1_wave_walk2<M>(qtype, w0, w0 + row_bytes, true, xq, xd, k, nblk, tsz, lane, even0, even1, odd0, odd1);
        } else {
            const bool has1 = row1 < n;
            ls1_wave_walk2<M>(qtype, w0, has1 ? w0 + row_bytes : w0, has1, xq, xd, k, nblk, tsz, lane, even0, even1, odd0, odd1);
        }
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const float r0 = (0.f + ls1_lane0_sum(even0[t])) + ls1_lane0_sum(odd0[t]);
            if (lane == 0) {
                y[(size_t) t * (size_t) n + (size_t) row0] = r0;
            }
            // Uniform: true for every pair of the first loop form.
            if (M <= 6 || row1 < n) {
                const float r1 = (0.f + ls1_lane0_sum(even1[t])) + ls1_lane0_sum(odd1[t]);
                if (lane == 0) {
                    y[(size_t) t * (size_t) n + (size_t) row1] = r1;
                }
            }
        }
    }
    // The odd row, in the group the pair loop would have given it.
    if constexpr (M <= 6) {
        const int last = n >> 1;
        if ((n & 1) != 0 && (last % (int) gridDim.x) == (int) blockIdx.x) {
#pragma unroll
            for (int t = 0; t < M; ++t) {
                even0[t] = 0.f;
                even1[t] = 0.f;
                odd0[t] = 0.f;
                odd1[t] = 0.f;
            }
            const int row0 = last << 1;
            const uint8_t * w0 = W + (size_t) row0 * row_bytes;
            ls1_wave_walk2<M>(qtype, w0, w0, false, xq, xd, k, nblk, tsz, lane, even0, even1, odd0, odd1);
#pragma unroll
            for (int t = 0; t < M; ++t) {
                const float r0 = (0.f + ls1_lane0_sum(even0[t])) + ls1_lane0_sum(odd0[t]);
                if (lane == 0) {
                    y[(size_t) t * (size_t) n + (size_t) row0] = r0;
                }
            }
        }
    }
}

// Strided-output verify GEMV. y holds m rows
// of n floats at stride y_stride (row r at y + r * y_stride); xq/xd are the
// contiguous [m][k] the quant produced. Same per-thread products and order
// as superroc_fp4_k_gemv_verify_mt, no staging launch.
template <int M>
__global__ void superroc_fp4_k_gemv_verify_mt_strided(
    int qtype, const uint8_t* W, size_t row_bytes, const int8_t* xq,
    const float* xd, float* y, int k, int n, int y_stride) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int tsz = superroc_fp4_type_size(qtype);
  const int nblk = k >> 5;
  const int lane = (int)threadIdx.x;
  float even0[M];
  float even1[M];
  float odd0[M];
  float odd1[M];
  const int npair = M <= 6 ? (n >> 1) : ((n + 1) >> 1);
  for (int pair = (int)blockIdx.x; pair < npair; pair += (int)gridDim.x) {
    const int row0 = pair << 1;
    const int row1 = row0 + 1;
#pragma unroll
    for (int t = 0; t < M; ++t) {
      even0[t] = 0.f;
      even1[t] = 0.f;
      odd0[t] = 0.f;
      odd1[t] = 0.f;
    }
    const uint8_t* w0 = W + (size_t)row0 * row_bytes;
    if constexpr (M <= 6) {
      ls1_wave_walk2<M>(qtype, w0, w0 + row_bytes, true, xq, xd, k, nblk, tsz,
                       lane, even0, even1, odd0, odd1);
    } else {
      const bool has1 = row1 < n;
      ls1_wave_walk2<M>(qtype, w0, has1 ? w0 + row_bytes : w0, has1, xq, xd, k,
                       nblk, tsz, lane, even0, even1, odd0, odd1);
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
      const float r0 =
          (0.f + ls1_lane0_sum(even0[t])) + ls1_lane0_sum(odd0[t]);
      if (lane == 0) {
        y[(size_t)t * (size_t)y_stride + (size_t)row0] = r0;
      }
      if (M <= 6 || row1 < n) {
        const float r1 =
            (0.f + ls1_lane0_sum(even1[t])) + ls1_lane0_sum(odd1[t]);
        if (lane == 0) {
          y[(size_t)t * (size_t)y_stride + (size_t)row1] = r1;
        }
      }
    }
  }
  if constexpr (M <= 6) {
    const int last = n >> 1;
    if ((n & 1) != 0 && (last % (int)gridDim.x) == (int)blockIdx.x) {
#pragma unroll
      for (int t = 0; t < M; ++t) {
        even0[t] = 0.f;
        even1[t] = 0.f;
        odd0[t] = 0.f;
        odd1[t] = 0.f;
      }
      const int row0 = last << 1;
      const uint8_t* w0 = W + (size_t)row0 * row_bytes;
      ls1_wave_walk2<M>(qtype, w0, w0, false, xq, xd, k, nblk, tsz, lane, even0,
                       even1, odd0, odd1);
#pragma unroll
      for (int t = 0; t < M; ++t) {
        const float r0 =
            (0.f + ls1_lane0_sum(even0[t])) + ls1_lane0_sum(odd0[t]);
        if (lane == 0) {
          y[(size_t)t * (size_t)y_stride + (size_t)row0] = r0;
        }
      }
    }
  }
}

// Columns first..first+M-1 of every pair of weight rows this block owns, on one wave. No LDS and no
// barrier, so each column keeps the one-row arithmetic.
template <int M>
__device__ __forceinline__ void ls1_verify_columns(int qtype, const uint8_t * W, size_t row_bytes, const int8_t * xq,
                                                   const float * xd, float * y, int k, int n, int first) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int lane = (int) threadIdx.x & 31;
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k >> 5;
    const int npair = (n + 1) >> 1;
    const int8_t * wxq = xq + (size_t) first * (size_t) k;
    const float * wxd = xd + (size_t) first * (size_t) nblk;
    float * wy = y + (size_t) first * (size_t) n;
    float even0[M];
    float even1[M];
    float odd0[M];
    float odd1[M];
    for (int pair = (int) blockIdx.x; pair < npair; pair += (int) gridDim.x) {
        const int row0 = pair << 1;
        const int row1 = row0 + 1;
#pragma unroll
        for (int t = 0; t < M; ++t) {
            even0[t] = 0.f;
            even1[t] = 0.f;
            odd0[t] = 0.f;
            odd1[t] = 0.f;
        }
        const uint8_t * w0 = W + (size_t) row0 * row_bytes;
        const bool has1 = row1 < n;
        ls1_wave_walk2<M>(qtype, w0, has1 ? w0 + row_bytes : w0, has1, wxq, wxd, k, nblk, tsz, lane, even0, even1, odd0,
                          odd1, true);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const float r0 = (0.f + ls1_lane0_sum(even0[t])) + ls1_lane0_sum(odd0[t]);
            if (lane == 0) {
                wy[(size_t) t * (size_t) n + (size_t) row0] = r0;
            }
            if (has1) {
                const float r1 = (0.f + ls1_lane0_sum(even1[t])) + ls1_lane0_sum(odd1[t]);
                if (lane == 0) {
                    wy[(size_t) t * (size_t) n + (size_t) row1] = r1;
                }
            }
        }
    }
}

// Columns 17..32, the rows of several requests: Full waves of eight columns and one of MB. The waves of
// a block walk the same pairs side by side, so the weights come from memory once.
template <int Full, int MB>
__global__ void superroc_fp4_ls1_k_gemv_verify_waves(int qtype, const uint8_t * W, size_t row_bytes, const int8_t * xq,
                                                    const float * xd, float * y, int k, int n) {
    const int wave = (int) threadIdx.x >> 5;
    if (wave < Full) {
        ls1_verify_columns<8>(qtype, W, row_bytes, xq, xd, y, k, n, wave * 8);
    } else {
        ls1_verify_columns<MB>(qtype, W, row_bytes, xq, xd, y, k, n, Full * 8);
    }
}

// Columns 0..7 in the first wave, columns 8..8+MB-1 in the second. Both waves walk the same pair
// of weight rows with the pair loop above; neither uses LDS or a barrier, so each column keeps
// the one-row arithmetic and the weights are fetched from memory once for up to 16 columns.
template <int MB>
__global__ void superroc_fp4_ls1_k_gemv_verify_two_waves(int qtype, const uint8_t * W, size_t row_bytes,
                                                        const int8_t * xq, const float * xd,
                                                        float * y, int k, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int wave = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k >> 5;
    const int8_t * wxq = wave == 0 ? xq : xq + (size_t) 8 * (size_t) k;
    const float * wxd = wave == 0 ? xd : xd + (size_t) 8 * (size_t) nblk;
    float * wy = wave == 0 ? y : y + (size_t) 8 * (size_t) n;
    if (wave == 0) {
        float even0[8];
        float even1[8];
        float odd0[8];
        float odd1[8];
        const int npair = (n + 1) >> 1;
        for (int pair = (int) blockIdx.x; pair < npair; pair += (int) gridDim.x) {
            const int row0 = pair << 1;
            const int row1 = row0 + 1;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                even0[t] = 0.f;
                even1[t] = 0.f;
                odd0[t] = 0.f;
                odd1[t] = 0.f;
            }
            const uint8_t * w0 = W + (size_t) row0 * row_bytes;
            const bool has1 = row1 < n;
            ls1_wave_walk2<8>(qtype, w0, has1 ? w0 + row_bytes : w0, has1, wxq, wxd, k, nblk, tsz, lane, even0, even1,
                              odd0, odd1, true);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float r0 = (0.f + ls1_lane0_sum(even0[t])) + ls1_lane0_sum(odd0[t]);
                if (lane == 0) {
                    wy[(size_t) t * (size_t) n + (size_t) row0] = r0;
                }
                if (row1 < n) {
                    const float r1 = (0.f + ls1_lane0_sum(even1[t])) + ls1_lane0_sum(odd1[t]);
                    if (lane == 0) {
                        wy[(size_t) t * (size_t) n + (size_t) row1] = r1;
                    }
                }
            }
        }
    } else {
        float even0[MB];
        float even1[MB];
        float odd0[MB];
        float odd1[MB];
        const int npair = MB <= 6 ? (n >> 1) : ((n + 1) >> 1);
        for (int pair = (int) blockIdx.x; pair < npair; pair += (int) gridDim.x) {
            const int row0 = pair << 1;
            const int row1 = row0 + 1;
#pragma unroll
            for (int t = 0; t < MB; ++t) {
                even0[t] = 0.f;
                even1[t] = 0.f;
                odd0[t] = 0.f;
                odd1[t] = 0.f;
            }
            const uint8_t * w0 = W + (size_t) row0 * row_bytes;
            if constexpr (MB <= 6) {
                ls1_wave_walk2<MB>(qtype, w0, w0 + row_bytes, true, wxq, wxd, k, nblk, tsz, lane, even0, even1, odd0,
                                   odd1, true);
            } else {
                const bool has1 = row1 < n;
                ls1_wave_walk2<MB>(qtype, w0, has1 ? w0 + row_bytes : w0, has1, wxq, wxd, k, nblk, tsz, lane, even0,
                                   even1, odd0, odd1, true);
            }
#pragma unroll
            for (int t = 0; t < MB; ++t) {
                const float r0 = (0.f + ls1_lane0_sum(even0[t])) + ls1_lane0_sum(odd0[t]);
                if (lane == 0) {
                    wy[(size_t) t * (size_t) n + (size_t) row0] = r0;
                }
                if (MB <= 6 || row1 < n) {
                    const float r1 = (0.f + ls1_lane0_sum(even1[t])) + ls1_lane0_sum(odd1[t]);
                    if (lane == 0) {
                        wy[(size_t) t * (size_t) n + (size_t) row1] = r1;
                    }
                }
            }
        }
        if constexpr (MB <= 6) {
            const int last = n >> 1;
            if ((n & 1) != 0 && (last % (int) gridDim.x) == (int) blockIdx.x) {
#pragma unroll
                for (int t = 0; t < MB; ++t) {
                    even0[t] = 0.f;
                    even1[t] = 0.f;
                    odd0[t] = 0.f;
                    odd1[t] = 0.f;
                }
                const int row0 = last << 1;
                const uint8_t * w0 = W + (size_t) row0 * row_bytes;
                ls1_wave_walk2<MB>(qtype, w0, w0, false, wxq, wxd, k, nblk, tsz, lane, even0, even1, odd0, odd1, true);
#pragma unroll
                for (int t = 0; t < MB; ++t) {
                    const float r0 = (0.f + ls1_lane0_sum(even0[t])) + ls1_lane0_sum(odd0[t]);
                    if (lane == 0) {
                        wy[(size_t) t * (size_t) n + (size_t) row0] = r0;
                    }
                }
            }
        }
    }
}

// Nine to 64 columns with one read of every weight row. A group holds one wave per eight columns
// and all of them walk the same pair of weight rows with the pair loop above. The last wave takes
// the last eight columns and stores only those no earlier wave owns, so no column is padded. No
// LDS and no barrier: each column keeps the one-row arithmetic.
__global__ void __launch_bounds__(256, 1)
superroc_fp4_ls1_k_gemv_tiles(int qtype, const uint8_t * W, size_t row_bytes,
                              const int8_t * xq, const float * xd,
                              float * y, int k, int n, int m) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr int M = 8;
    const int lane = (int) threadIdx.x & 31;
    const int tile = ((int) threadIdx.x >> 5) * M;
    const int base = tile < m - M ? tile : m - M;
    const int skip = tile - base;
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k >> 5;
    xq += (size_t) base * (size_t) k;
    xd += (size_t) base * (size_t) nblk;
    y += (size_t) base * (size_t) n;
    const int npair = (n + 1) >> 1;
    for (int pair = (int) blockIdx.x; pair < npair; pair += (int) gridDim.x) {
        const int row0 = pair << 1;
        const int row1 = row0 + 1;
        const bool has1 = row1 < n;
        float even0[M]{}, even1[M]{}, odd0[M]{}, odd1[M]{};
        const uint8_t * w0 = W + (size_t) row0 * row_bytes;
        ls1_wave_walk2<M>(qtype, w0, has1 ? w0 + row_bytes : w0, has1, xq, xd, k, nblk, tsz, lane,
                          even0, even1, odd0, odd1);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const float r0 = (0.f + ls1_lane0_sum(even0[t])) + ls1_lane0_sum(odd0[t]);
            const float r1 = (0.f + ls1_lane0_sum(even1[t])) + ls1_lane0_sum(odd1[t]);
            if (lane == 0 && t >= skip) {
                y[(size_t) t * (size_t) n + (size_t) row0] = r0;
                if (has1) y[(size_t) t * (size_t) n + (size_t) row1] = r1;
            }
        }
    }
}

extern "C" int superroc_fp4_gemv_q8_tiles(int qtype, const void * W, const int8_t * xq,
                                          const float * xd, float * y, int k, int n, int m,
                                          hipStream_t stream) {
    const size_t rb = superroc_fp4_row_bytes(qtype, k);
    if (!W || !xq || !xd || !y || rb == 0 || n <= 0 || (k % 32) != 0 ||
        m <= SUPERROC_FP4_LS1_MAX_M || m > SUPERROC_FP4_TILES_MAX_M ||
        (qtype != SUPERROC_FP4_Q4_0_ROCMFP4 && qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST)) {
        return SUPERROC_FP4_ERR_ARG;
    }
    const int waves = (m + SUPERROC_FP4_LS1_MAX_M - 1) / SUPERROC_FP4_LS1_MAX_M;
    const int npair = (n + 1) >> 1;
    const int grid = ls1_pair_groups(npair);
    superroc_fp4_ls1_k_gemv_tiles<<<(unsigned) grid, (unsigned) (32 * waves), 0, stream>>>(
        qtype, static_cast<const uint8_t *>(W), rb, xq, xd, y, k, n, m);
    return ls1_chk("gemv q8 tiles");
}

// Narrow verification for the FAST 2560-wide projection. Independent
// wave32 groups reuse the same activation lines. No workgroup barriers.
template<int M>
__global__ void __launch_bounds__(128)
fn_verify80(const uint8_t* W, const int8_t* xq, const float* xd, float* y, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr int k = 2560, rb = 80 * 17;
    const int lane = threadIdx.x & 31;
    const int pair = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (pair >= n / 2) return;
    const uint8_t* w = W + static_cast<size_t>(2 * pair) * rb;
    float a[M] = {}, b[M] = {}, c[M] = {}, d[M] = {};
    ls1_wave_walk2<M>(SUPERROC_FP4_Q4_0_ROCMFP4_FAST, w, w + rb, true,
                      xq, xd, k, 80, 17, lane, a, b, c, d);
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float u = (0.f + ls1_lane0_sum(a[t])) + ls1_lane0_sum(c[t]);
        const float v = (0.f + ls1_lane0_sum(b[t])) + ls1_lane0_sum(d[t]);
        if (lane == 0) {
            const size_t i = static_cast<size_t>(t) * n + pair * 2;
            y[i] = u;
            y[i + 1] = v;
        }
    }
}

// The two input projections share an activation and no dependencies.
// Each wave owns exactly the pair it would have in an independent launch.
// Keep the original alternating block sums and reduction tree.
template<int M>
__device__ __forceinline__ void fn_dense31_pair(
    const uint8_t* qkv, const uint8_t* gate, const int8_t* xq, const float* xd,
    float* yqkv, float* yz, int block) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr int k = 2560, nb = 80, tsz = 17, rb = nb * tsz;
    const int lane = threadIdx.x;
    const bool z = block >= 5120;
    const int row = (block - (z ? 5120 : 0)) * 2;
    const int n = z ? 6144 : 10240;
    const auto* w0 = (z ? gate : qkv) + row * rb;
    float* out = (z ? yz : yqkv) + row;
    float e0[M]{}, e1[M]{}, o0[M]{}, o1[M]{};
    ls1_wave_walk2<M>(SUPERROC_FP4_Q4_0_ROCMFP4_FAST, w0, w0 + rb, true,
                      xq, xd, k, nb, tsz, lane, e0, e1, o0, o1);
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float a = (0.f + ls1_lane0_sum(e0[t])) + ls1_lane0_sum(o0[t]);
        const float b = (0.f + ls1_lane0_sum(e1[t])) + ls1_lane0_sum(o1[t]);
        if (lane == 0) {
            out[t * n] = a;
            out[t * n + 1] = b;
        }
    }
}

template<int M>
__global__ void fn_dense31_kernel(const uint8_t* qkv, const uint8_t* gate,
                                  const int8_t* xq, const float* xd,
                                  float* yqkv, float* yz) {
    fn_dense31_pair<M>(qkv, gate, xq, xd, yqkv, yz, blockIdx.x);
}

extern "C" int superroc_fp4_dense31(const void* qkv, const void* gate,
                                     const int8_t* xq, const float* xd,
                                     float* yqkv, float* yz, int m,
                                     hipStream_t stream) {
    if (!qkv || !gate || !xq || !xd || !yqkv || !yz || m < 1 || m > 8)
        return SUPERROC_FP4_ERR_ARG;
    const auto* a = static_cast<const uint8_t*>(qkv);
    const auto* b = static_cast<const uint8_t*>(gate);
    if (m == 1) {
        // Preserve the two original 64-thread launch geometries and sums.
        constexpr int type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
        const Ls1ListDev qa{a, yqkv, xq, xd, 1360, 10240, 2048, type, 17};
        const Ls1ListDev gz{b, yz, xq, xd, 1360, 6144, 6144, type, 17};
        const Ls1ListDev empty{};
        superroc_fp4_k_gemv_q8_list<<<8192, 64, 0, stream>>>(
            qa, gz, empty, empty, empty, empty, 2, 2560);
    } else {
        switch (m) {
            case 2: fn_dense31_kernel<2><<<8192, 32, 0, stream>>>(a, b, xq, xd, yqkv, yz); break;
            case 3: fn_dense31_kernel<3><<<8192, 32, 0, stream>>>(a, b, xq, xd, yqkv, yz); break;
            case 4: fn_dense31_kernel<4><<<8192, 32, 0, stream>>>(a, b, xq, xd, yqkv, yz); break;
            case 5: fn_dense31_kernel<5><<<8192, 32, 0, stream>>>(a, b, xq, xd, yqkv, yz); break;
            case 6: fn_dense31_kernel<6><<<8192, 32, 0, stream>>>(a, b, xq, xd, yqkv, yz); break;
            case 7: fn_dense31_kernel<7><<<8192, 32, 0, stream>>>(a, b, xq, xd, yqkv, yz); break;
            case 8: fn_dense31_kernel<8><<<8192, 32, 0, stream>>>(a, b, xq, xd, yqkv, yz); break;
        }
    }
    return ls1_chk("Flash Next QKV and gate");
}

// Match SmallGemmKernel<F16, M, false, true> on the aligned K=2560
// stack. Only the order of loads is changed to limit register pressure.
template<int M>
__device__ __forceinline__ void fn_alpha32_row(
    const ushort4* ab, const float4* x, float* out, int row) {
    const int lane = threadIdx.x & 31;
    float acc[M]{};
#pragma unroll 1
    for (int i = lane; i < 640; i += 32) {
        const ushort4 h = ab[row * 640 + i];
        const float a = __half2float(__ushort_as_half(h.x));
        const float b = __half2float(__ushort_as_half(h.y));
        const float c = __half2float(__ushort_as_half(h.z));
        const float d = __half2float(__ushort_as_half(h.w));
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const float4 v = x[t * 640 + i];
            float sum = __builtin_fmaf(a, v.x, acc[t]);
            sum = __builtin_fmaf(b, v.y, sum);
            sum = __builtin_fmaf(c, v.z, sum);
            sum = __builtin_fmaf(d, v.w, sum);
            asm volatile("" : "+v"(sum));
            acc[t] = sum;
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        float s = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
        if (!lane) out[t * 96 + row] = s;
    }
}

// One wave per pair at every width, including M=1. The first group of
// 32 lanes folds blocks 64..79 onto 0..15, followed by the 32..63 group.
// This preserves the original two-warp sum, including the initial +0.
// EarlySums: see early_sums of ls1_verify_dot2.
template<int M, int Blocks = 80, bool EarlySums = false>
__device__ __forceinline__ void fn_dense47_step(
        const int4* codes, const uint8_t* scales, const int8_t* xq,
        const float* xd, int base, int qb, float* a, float* b) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int index = base + Blocks * r + qb;
        const int4 payload = codes[index];
        const int words[] = {payload.x, payload.y, payload.z, payload.w};
        ls1_blk32 c;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int2 v = ls1_fp4_codebook16(words[i]);
            c.vx[i] = v.x;
            c.vy[i] = v.y;
        }
        c.slo = c.shi = superroc_fp4_ue4m3_half(scales[index]);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int k = t * Blocks + qb;
            float& sum = (r ? b : a)[t];
            sum += ls1_dot_blk32(c, xq + 32 * k, xd[k]);
            if constexpr (EarlySums) asm volatile("" : "+v"(sum));
        }
    }
}

template<int M>
__global__ void fn_dense47_kernel(
    const int4* codes, const int8_t* xq, const float* xd, float* yqkv, float* yz,
    const ushort4* ab, const float4* x, float* alpha_beta) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (blockIdx.x < 96) {
        fn_alpha32_row<M>(ab, x, alpha_beta, int(blockIdx.x));
        return;
    }
    const int row = (int(blockIdx.x) - 96) * 2;
    const int lane = threadIdx.x;
    const int base = row * 80;
    const auto* scales = reinterpret_cast<const uint8_t*>(codes + 16384 * 80);
    float e0[M]{}, e1[M]{}, o0[M]{}, o1[M]{};
    fn_dense47_step<M>(codes, scales, xq, xd, base, lane, e0, e1);
    fn_dense47_step<M>(codes, scales, xq, xd, base, lane + 32, o0, o1);
    if (lane < 16)
        fn_dense47_step<M>(codes, scales, xq, xd, base, lane + 64, e0, e1);
    float* out = row < 10240 ? yqkv + row : yz + (row - 10240);
    const int stride = row < 10240 ? 10240 : 6144;
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float a = (0.f + ls1_lane0_sum(e0[t])) + ls1_lane0_sum(o0[t]);
        const float b = (0.f + ls1_lane0_sum(e1[t])) + ls1_lane0_sum(o1[t]);
        if (!lane) {
            out[t * stride] = a;
            out[t * stride + 1] = b;
        }
    }
}


// Identical even/odd accumulation to ls1_wave_walk2 for 80 and 192 blocks.
template<int M, int Blocks, int Rows>
__global__ void fn_attn48_kernel(const int4* codes, const int8_t* xq,
                                 const float* xd, float* out) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(Blocks == 80 || Blocks == 192);
    // The widths that run out of registers with every block loaded first.
    constexpr bool kEarly = Blocks == 192 ? M >= 2 : M == 8;
    const int row = int(blockIdx.x) * 2, lane = threadIdx.x;
    const int base = row * Blocks;
    const auto* scales = reinterpret_cast<const uint8_t*>(codes + Rows * Blocks);
    float e0[M]{}, e1[M]{}, o0[M]{}, o1[M]{};
#pragma unroll
    for (int j = 0; j < Blocks / 64; ++j) {
        fn_dense47_step<M, Blocks, kEarly>(codes, scales, xq, xd, base, lane + j * 64, e0, e1);
        fn_dense47_step<M, Blocks, kEarly>(codes, scales, xq, xd, base, lane + j * 64 + 32, o0, o1);
    }
    if constexpr (Blocks == 80) {
        if (lane < 16)
            fn_dense47_step<M, Blocks, kEarly>(codes, scales, xq, xd, base, lane + 64, e0, e1);
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float a = (0.f + ls1_lane0_sum(e0[t])) + ls1_lane0_sum(o0[t]);
        const float b = (0.f + ls1_lane0_sum(e1[t])) + ls1_lane0_sum(o1[t]);
        if (!lane) {
            out[t * Rows + row] = a;
            out[t * Rows + row + 1] = b;
        }
    }
}

template<int M = 1>
static void launch_attn48(const int4* packed, const int8_t* xq, const float* xd,
                          float* y, int k, int m, hipStream_t stream) {
    if (m == M) {
        if (k == 2560)
            fn_attn48_kernel<M, 80, 12288><<<6144, 32, 0, stream>>>(packed, xq, xd, y);
        else
            fn_attn48_kernel<M, 192, 2560><<<1280, 32, 0, stream>>>(packed, xq, xd, y);
    } else if constexpr (M < 8) {
        launch_attn48<M + 1>(packed, xq, xd, y, k, m, stream);
    }
}

extern "C" int superroc_fp4_attn48(const void* packed, const int8_t* xq, const float* xd,
                           float* y, int k, int n, int m, hipStream_t stream) {
    if (!packed || !xq || !xd || !y || m < 1 || m > 8 ||
        reinterpret_cast<uintptr_t>(packed) % 16 ||
        !((k == 2560 && n == 12288) || (k == 6144 && n == 2560)))
        return SUPERROC_FP4_ERR_ARG;
    launch_attn48(static_cast<const int4*>(packed), xq, xd, y, k, m, stream);
    return ls1_chk("fp4 attn48");
}

// Qwen4's stacked F16 projection uses Bf16SplitGemvKernel<M,4,true>.
// Each wave takes 512 contiguous values and publishes an independent total.
template<int M>
__device__ __forceinline__ void q4_ab69(
        const ushort4* ab, const float4* x, float* out, float* part,
        int row, int skip) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int lane = int(threadIdx.x) & 31;
    const int wave = int(threadIdx.x) >> 5;
    float acc[M]{};
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const int i = wave * 128 + j * 32 + lane;
        const ushort4 h = ab[row * 512 + i];
        const float a = __half2float(__ushort_as_half(h.x));
        const float b = __half2float(__ushort_as_half(h.y));
        const float c = __half2float(__ushort_as_half(h.z));
        const float d = __half2float(__ushort_as_half(h.w));
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const float4 v = x[t * 512 + i];
            float s = __builtin_fmaf(a, v.x, acc[t]);
            s = __builtin_fmaf(b, v.y, s);
            s = __builtin_fmaf(c, v.z, s);
            s = __builtin_fmaf(d, v.w, s);
            asm volatile("" : "+v"(s));
            acc[t] = s;
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float v = ls1_lane0_sum(acc[t]);
        if (!lane) part[wave * M + t] = v;
    }
    __syncthreads();
    if (int(threadIdx.x) < M && int(threadIdx.x) >= skip) {
        const int t = int(threadIdx.x);
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < 4; ++w) v += part[w * M + t];
        out[t * 64 + row] = v;
    }
}

template<int M>
__device__ __forceinline__ void q4_step69(
        const int4* codes, const uint16_t* scales, const int8_t* xq,
        const float* xd, int base, int qb, float* a, float* b) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int index = base + 64 * r + qb;
        const int4 payload = codes[index];
        const int words[] = {payload.x, payload.y, payload.z, payload.w};
        ls1_blk32 c;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int2 v = ls1_fp4_codebook16(words[i]);
            c.vx[i] = v.x;
            c.vy[i] = v.y;
        }
        const unsigned both = scales[index];
        c.slo = superroc_fp4_ue4m3_half(both & 255u);
        c.shi = superroc_fp4_ue4m3_half(both >> 8);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int k = t * 64 + qb;
            (r ? b : a)[t] += ls1_dot_blk32(c, xq + 32 * k, xd[k]);
        }
    }
}

// One to four input rows in the order the memory likes best: every weight block
// of the lane first, then all inputs, each sum finished before the next. Left to
// itself the compiler puts the unpacking between the loads. The additions keep
// their order. With more rows the plain walk is faster.
template<int M>
__device__ __forceinline__ void q4_rows69(
        const int4* codes, const uint16_t* scales, const int8_t* xq,
        const float* xd, int base, int lane, float (&sums)[2][2][M]) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(M <= 4);
    int4 raw[2][2];
    unsigned both[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int index = base + 64 * r + 32 * h + lane;
            raw[h][r] = codes[index];
            both[h][r] = scales[index];
        }
    // Keep the loads here: the compiler would move each one to its first use.
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int r = 0; r < 2; ++r)
            asm volatile("" : "+v"(raw[h][r].x), "+v"(raw[h][r].y),
                         "+v"(raw[h][r].z), "+v"(raw[h][r].w), "+v"(both[h][r]));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int qb = lane + 32 * h;
        int in[M][8];
        float scale[M];
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int k = t * 64 + qb;
            const int4* q = reinterpret_cast<const int4*>(xq + 32 * k);
            const int4 lo = q[0], hi = q[1];
            in[t][0] = lo.x;
            in[t][1] = lo.y;
            in[t][2] = lo.z;
            in[t][3] = lo.w;
            in[t][4] = hi.x;
            in[t][5] = hi.y;
            in[t][6] = hi.z;
            in[t][7] = hi.w;
            scale[t] = xd[k];
        }
#pragma unroll
        for (int t = 0; t < M; ++t)
            asm volatile("" : "+v"(in[t][0]), "+v"(in[t][4]), "+v"(scale[t]));
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int words[] = {raw[h][r].x, raw[h][r].y, raw[h][r].z, raw[h][r].w};
            ls1_blk32 c;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int2 v = ls1_fp4_codebook16(words[i]);
                c.vx[i] = v.x;
                c.vy[i] = v.y;
            }
            c.slo = superroc_fp4_ue4m3_half(both[h][r] & 255u);
            c.shi = superroc_fp4_ue4m3_half(both[h][r] >> 8);
#pragma unroll
            for (int t = 0; t < M; ++t) {
                sums[h][r][t] += ls1_dot_blk32(c, reinterpret_cast<const int8_t*>(in[t]), scale[t]);
                asm volatile("" : "+v"(sums[h][r][t]));
            }
        }
    }
}

template<int M, bool Tiled = false, bool LoadsFirst = false>
__global__ void q4_dense69_kernel(
        const int4* codes, const int8_t* xq, const float* xd, float* yqkv,
        float* yz, const ushort4* ab, const float4* x, float* alpha_beta,
        int rows) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    // Adjacent CTAs use the same weights, one CTA per eight rows. For a
    // short tail, let the last CTA read the last eight legal rows and
    // suppress overlapping stores. All input, reduction and output strides
    // are unchanged.
    int tile = int(blockIdx.x);
    int skip = 0;
    if constexpr (Tiled) {
        static_assert(M == 8);
        const int first = tile * M;
        const int start = first < rows - M ? first : rows - M;
        skip = first - start;
        xq += start * 2048;
        xd += start * 64;
        x += start * 512;
        alpha_beta += start * 64;
        yqkv += start * 8192;
        yz += start * 4096;
        tile = int(blockIdx.y);
    }
    if (tile < 64) {
        // Shared memory also limits how many groups run at once. 12800 bytes
        // let five share a compute unit, ten waves per SIMD: the fastest number
        // for the loads-first walk.
        __shared__ float part[LoadsFirst ? 3200 : 4 * M];
        q4_ab69<M>(ab, x, alpha_beta, part, tile, skip);
        return;
    }
    const int row = ((tile - 64) * 4 + (int(threadIdx.x) >> 5)) * 2;
    const int lane = int(threadIdx.x) & 31;
    const auto* scales = reinterpret_cast<const uint16_t*>(codes + 12288 * 64);
    float sums[2][2][M]{};
    auto &e0 = sums[0][0], &e1 = sums[0][1], &o0 = sums[1][0], &o1 = sums[1][1];
    if constexpr (LoadsFirst) {
        q4_rows69<M>(codes, scales, xq, xd, row * 64, lane, sums);
    } else {
        q4_step69<M>(codes, scales, xq, xd, row * 64, lane, e0, e1);
        q4_step69<M>(codes, scales, xq, xd, row * 64, lane + 32, o0, o1);
    }
    float* out = row < 8192 ? yqkv + row : yz + (row - 8192);
    const int stride = row < 8192 ? 8192 : 4096;
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float a = (0.f + ls1_lane0_sum(e0[t])) + ls1_lane0_sum(o0[t]);
        const float b = (0.f + ls1_lane0_sum(e1[t])) + ls1_lane0_sum(o1[t]);
        if (!lane && t >= skip) {
            out[t * stride] = a;
            out[t * stride + 1] = b;
        }
    }
}

// The output uses 128 FAST blocks. Keep alternating 32-block sums.
template<int M>
__global__ void q4_out69_kernel(const int4* codes, const int8_t* xq,
                                 const float* xd, float* out) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    // The widths that run out of registers with every block loaded first.
    constexpr bool kEarly = M >= 4;
    const int row = int(blockIdx.x) * 2, lane = threadIdx.x;
    const auto* scales = reinterpret_cast<const uint8_t*>(codes + 2048 * 128);
    float e0[M]{}, e1[M]{}, o0[M]{}, o1[M]{};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        fn_dense47_step<M, 128, kEarly>(codes, scales, xq, xd, row*128, lane+j*64, e0, e1);
        fn_dense47_step<M, 128, kEarly>(codes, scales, xq, xd, row*128, lane+j*64+32, o0, o1);
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float a = (0.f + ls1_lane0_sum(e0[t])) + ls1_lane0_sum(o0[t]);
        const float b = (0.f + ls1_lane0_sum(e1[t])) + ls1_lane0_sum(o1[t]);
        if (!lane) {
            out[t * 2048 + row] = a;
            out[t * 2048 + row + 1] = b;
        }
    }
}

// One to four rows load every weight block first. SUPERROC_Q4_DENSE_ROWS4=0
// keeps the plain walk.
static bool q4_dense_rows4() {
    static const bool on = [] {
        const char* v = ::superroc::core::GetEnv("SUPERROC_Q4_DENSE_ROWS4");
        return !v || v[0] != '0' || v[1];
    }();
    return on;
}

template<int M = 1>
static void q4_launch69(const int4* packed, const int8_t* xq, const float* xd,
                        float* y, float* yz, const ushort4* ab, const float4* x,
                        float* alpha_beta, int m, hipStream_t stream) {
    if (m == M) {
        if constexpr (M <= 4) {
            if (yz && q4_dense_rows4()) {
                q4_dense69_kernel<M, false, true><<<1600, 128, 0, stream>>>(
                    packed, xq, xd, y, yz, ab, x, alpha_beta, M);
                return;
            }
        }
        if (yz)
            q4_dense69_kernel<M><<<1600, 128, 0, stream>>>(
                packed, xq, xd, y, yz, ab, x, alpha_beta, M);
        else
            q4_out69_kernel<M><<<1024, 32, 0, stream>>>(packed, xq, xd, y);
    } else if constexpr (M < 8) {
        q4_launch69<M+1>(packed, xq, xd, y, yz, ab, x, alpha_beta, m, stream);
    }
}

extern "C" int superroc_fp4_q4_dense69(const void* packed, const int8_t* xq,
        const float* xd, float* yqkv, float* yz, const void* ab, const float* x,
        float* alpha_beta, int m, hipStream_t stream) {
    if (!packed || !xq || !xd || !yqkv || !yz || !ab || !x || !alpha_beta ||
        m < 1 || m > 8 || (reinterpret_cast<uintptr_t>(packed) |
        reinterpret_cast<uintptr_t>(xq) | reinterpret_cast<uintptr_t>(ab) |
        reinterpret_cast<uintptr_t>(x)) % 16)
        return SUPERROC_FP4_ERR_ARG;
    q4_launch69(static_cast<const int4*>(packed), xq, xd, yqkv, yz,
                static_cast<const ushort4*>(ab), reinterpret_cast<const float4*>(x),
                alpha_beta, m, stream);
    return ls1_chk("Qwen4 dense69 input");
}

// Paired waves run the original pairwise GEMV walk on each half of
// the same physical batch. No stream-slot allocation or pointer cache.
extern "C" int superroc_fp4_q4_gain129(const void* w, const void* wk, const void* wv,
        const float* x, float* scratch, float* y, float* yk, float* yv,
        int rows, hipStream_t stream) {
    if (!w || !x || !scratch || !y || rows < 9 || rows > 16 ||
        (reinterpret_cast<uintptr_t>(scratch) & 15u))
        return SUPERROC_FP4_ERR_ARG;
    const bool input = wk != nullptr;
    if (input ? (!wv || !yk || !yv) : (wv || yk || yv))
        return SUPERROC_FP4_ERR_ARG;
    const int k = input ? 2048 : 4096;
    const unsigned blocks = (k / 32) * rows;
    auto* q = reinterpret_cast<int8_t*>(scratch);
    float* d = scratch + rows * (k / 4);
    superroc_fp4_k_q8_1_quant<<<(blocks + 255) / 256, 256, 0, stream>>>(x, q, d, blocks);
    const auto project = [&](int type, const void* weight, float* out, int n) {
        return ls1_launch_rows_q8(type, static_cast<const uint8_t*>(weight),
                superroc_fp4_row_bytes(type, k), q, d, out, k, n, rows, stream);
    };
    if (project(SUPERROC_FP4_Q4_0_ROCMFP4_FAST, w, y, input ? 8192 : 2048) ||
        (input && (project(SUPERROC_FP4_Q4_0_ROCMFP4, wk, yk, 512) ||
                   project(SUPERROC_FP4_Q4_0_ROCMFP4, wv, yv, 512))))
        return SUPERROC_FP4_ERR_ARG;
    return ls1_chk("Qwen4 paired projections");
}

extern "C" int superroc_fp4_q4_dense129(const void* packed, const float* x, float* scratch,
        float* yqkv, float* yz, const void* ab, float* alpha_beta, int rows,
        hipStream_t stream) {
    if (!packed || !x || !scratch || !yqkv || !yz || !ab || !alpha_beta ||
        rows < 9 || rows > SUPERROC_FP4_TILES_MAX_M || (reinterpret_cast<uintptr_t>(packed) |
        reinterpret_cast<uintptr_t>(ab) | reinterpret_cast<uintptr_t>(x) |
        reinterpret_cast<uintptr_t>(scratch)) % 16)
        return SUPERROC_FP4_ERR_ARG;
    auto* q = reinterpret_cast<int8_t*>(scratch);
    float* d = scratch + rows * 512;
    const unsigned blocks = rows * 64;
    superroc_fp4_k_q8_1_quant<<<(blocks + 255) / 256, 256, 0, stream>>>(x, q, d, blocks);
    q4_dense69_kernel<8, true><<<dim3((rows + 7) / 8, 1600), 128, 0, stream>>>(
        static_cast<const int4*>(packed), q, d, yqkv, yz,
        static_cast<const ushort4*>(ab), reinterpret_cast<const float4*>(x),
        alpha_beta, rows);
    return ls1_chk("Qwen4 batched dense129 input");
}

extern "C" int superroc_fp4_q4_out69(const void* packed, const int8_t* xq,
        const float* xd, float* y, int m, hipStream_t stream) {
    if (!packed || !xq || !xd || !y || m < 1 || m > 8 ||
        reinterpret_cast<uintptr_t>(packed) % 16)
        return SUPERROC_FP4_ERR_ARG;
    q4_launch69(static_cast<const int4*>(packed), xq, xd, y, nullptr, nullptr,
                nullptr, nullptr, m, stream);
    return ls1_chk("Qwen4 dense69 output");
}

extern "C" int superroc_fp4_dense47(const void* packed, const int8_t* xq, const float* xd,
                          float* yqkv, float* yz, const void* ab, const float* x,
                          float* alpha_beta, int m, hipStream_t stream) {
    if (!packed || !xq || !xd || !yqkv || !yz || !ab || !x || !alpha_beta ||
        (reinterpret_cast<uintptr_t>(packed) | reinterpret_cast<uintptr_t>(ab) |
         reinterpret_cast<uintptr_t>(x)) % 16)
        return SUPERROC_FP4_ERR_ARG;
    const auto* w = static_cast<const int4*>(packed);
    const auto* h = static_cast<const ushort4*>(ab);
    const auto* v = reinterpret_cast<const float4*>(x);
    switch (m) {
        case 1: fn_dense47_kernel<1><<<8288, 32, 0, stream>>>(
                    w, xq, xd, yqkv, yz, h, v, alpha_beta); break;
        case 2: fn_dense47_kernel<2><<<8288, 32, 0, stream>>>(
                    w, xq, xd, yqkv, yz, h, v, alpha_beta); break;
        case 3: fn_dense47_kernel<3><<<8288, 32, 0, stream>>>(
                    w, xq, xd, yqkv, yz, h, v, alpha_beta); break;
        case 4: fn_dense47_kernel<4><<<8288, 32, 0, stream>>>(
                    w, xq, xd, yqkv, yz, h, v, alpha_beta); break;
        case 5: fn_dense47_kernel<5><<<8288, 32, 0, stream>>>(
                    w, xq, xd, yqkv, yz, h, v, alpha_beta); break;
        case 6: fn_dense47_kernel<6><<<8288, 32, 0, stream>>>(
                    w, xq, xd, yqkv, yz, h, v, alpha_beta); break;
        case 7: fn_dense47_kernel<7><<<8288, 32, 0, stream>>>(
                    w, xq, xd, yqkv, yz, h, v, alpha_beta); break;
        case 8: fn_dense47_kernel<8><<<8288, 32, 0, stream>>>(
                    w, xq, xd, yqkv, yz, h, v, alpha_beta); break;
        default: return SUPERROC_FP4_ERR_ARG;
    }
    return ls1_chk("Flash Next aligned QKV, gate and alpha/beta");
}

template<int M>
__global__ void fn_alpha32_kernel(
    const uint8_t* qkv, const uint8_t* gate, const int8_t* xq, const float* xd,
    float* yqkv, float* yz, const ushort4* ab, const float4* x, float* alpha_beta) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    // Put the longer alpha/beta waves first. CTA-uniform branch, including
    // when a CTA handles two independent 32-lane rows at M=1.
    constexpr int waves = M == 1 ? 2 : 1;
    const int block = int(blockIdx.x) - 96 / waves;
    if (block < 0) {
        fn_alpha32_row<M>(ab, x, alpha_beta, blockIdx.x * waves + threadIdx.x / 32);
        return;
    }
    if constexpr (M == 1) {
        // Same thread assignment as the two entries in the DENSE31 list.
        const bool z = block >= 2048;
        const int rows = z ? 6144 : 10240;
        const int stride = z ? 6144 : 2048;
        __shared__ float red[2];
        for (int row = z ? block - 2048 : block; row < rows; row += stride) {
            const auto* w = (z ? gate : qkv) + row * 1360;
            float sum = 0.f;
            for (int qb = threadIdx.x; qb < 80; qb += 64) {
                sum += ls1_dot_fp4_blk32_q8(SUPERROC_FP4_Q4_0_ROCMFP4_FAST,
                                            w + qb * 17, xq + qb * 32, xd[qb]);
            }
            sum = ls1_block_sum(sum, red);
            if (!threadIdx.x) (z ? yz : yqkv)[row] = sum;
        }
    } else {
        fn_dense31_pair<M>(qkv, gate, xq, xd, yqkv, yz, block);
    }
}

extern "C" int superroc_fp4_alpha32(const void* qkv, const void* gate, const int8_t* xq,
                          const float* xd, float* yqkv, float* yz, const void* ab,
                          const float* x, float* alpha_beta, int m, hipStream_t stream) {
    if (!qkv || !gate || !xq || !xd || !yqkv || !yz || !ab || !x || !alpha_beta ||
        (reinterpret_cast<uintptr_t>(ab) | reinterpret_cast<uintptr_t>(x)) % 16)
        return SUPERROC_FP4_ERR_ARG;
    const auto* a = static_cast<const uint8_t*>(qkv);
    const auto* b = static_cast<const uint8_t*>(gate);
    const auto* h = static_cast<const ushort4*>(ab);
    const auto* v = reinterpret_cast<const float4*>(x);
    switch (m) {
        case 1: fn_alpha32_kernel<1><<<8240, 64, 0, stream>>>(
                    a, b, xq, xd, yqkv, yz, h, v, alpha_beta); break;
        case 2: fn_alpha32_kernel<2><<<8288, 32, 0, stream>>>(
                    a, b, xq, xd, yqkv, yz, h, v, alpha_beta); break;
        case 3: fn_alpha32_kernel<3><<<8288, 32, 0, stream>>>(
                    a, b, xq, xd, yqkv, yz, h, v, alpha_beta); break;
        case 4: fn_alpha32_kernel<4><<<8288, 32, 0, stream>>>(
                    a, b, xq, xd, yqkv, yz, h, v, alpha_beta); break;
        case 5: fn_alpha32_kernel<5><<<8288, 32, 0, stream>>>(
                    a, b, xq, xd, yqkv, yz, h, v, alpha_beta); break;
        case 6: fn_alpha32_kernel<6><<<8288, 32, 0, stream>>>(
                    a, b, xq, xd, yqkv, yz, h, v, alpha_beta); break;
        case 7: fn_alpha32_kernel<7><<<8288, 32, 0, stream>>>(
                    a, b, xq, xd, yqkv, yz, h, v, alpha_beta); break;
        case 8: fn_alpha32_kernel<8><<<8288, 32, 0, stream>>>(
                    a, b, xq, xd, yqkv, yz, h, v, alpha_beta); break;
        default: return SUPERROC_FP4_ERR_ARG;
    }
    return ls1_chk("Flash Next QKV, gate and alpha/beta");
}

#include "src/core/rocm_fp4/fp4_check_matrix.inc"

// Launch n rows against m columns in Q8_1. Two rows per group, each pair past the grid wraps to
// another group, so a tall tensor launches at most SUPERROC_FP4_LS1_GEMV_WIDE_MAX waves.
static int ls1_launch_rows_q8(int qtype, const uint8_t * W, size_t rb, const int8_t * xq,
                              const float * xd, float * y, int k, int n, int m,
                              hipStream_t stream) {
    // One row has no read to overlap with: the 64-thread kernels stay 2 % faster over a whole pass.
    if (m == 1) {
        const int blocks = ls1_row_groups(n);
        if (blocks == n) {
            superroc_fp4_k_gemv_wide_q8_cta64<<<n, 64, 0, stream>>>(qtype, W, rb, xq, xd, y, k, n);
        } else {
            superroc_fp4_k_gemv_wide_q8_gs<<<blocks, 64, 0, stream>>>(qtype, W, rb, xq, xd, y, k, n);
        }
        return SUPERROC_FP4_OK;
    }
    using row_kn = void (*)(int, const uint8_t *, size_t, const int8_t *, const float *, float *,
                            int, int);
    if (check_matrix_takes(qtype, k, m)) {
        check_matrix_launch<false>(qtype, W, rb, xq, xd, y, k, n, m, stream);
        return SUPERROC_FP4_OK;
    }
    // Nine columns and more: one wave per eight columns, and every wave loads the activations of a
    // block of steps before it multiplies them. The two forms below finish each column's sum before
    // the next load, so a wave waits at every column, and the read of the weights and the arithmetic
    // add up instead of overlapping: 16 columns took 2.3 times as long as 8 on 19,968 x 6,656, and
    // take 1.5 times as long this way. Same arithmetic per column. SUPERROC_FP4_CHECK_TILES=0 brings
    // the old forms back.
    static const bool check_tiles = [] {
        const char * e = ::superroc::core::GetEnv("SUPERROC_FP4_CHECK_TILES");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    if (check_tiles && m >= 9 && m <= 32) {
        const int npair = (n + 1) >> 1;
        const int grid = ls1_pair_groups(npair);
        superroc_fp4_ls1_k_gemv_tiles<<<(unsigned) grid, (unsigned) (32 * ((m + 7) >> 3)), 0, stream>>>(
            qtype, W, rb, xq, xd, y, k, n, m);
        return SUPERROC_FP4_OK;
    }
    // Columns 9..16: the first 8 columns on wave 0, the rest on wave 1, one
    // read of each weight block for the whole block of rows.
    if (m >= 9 && m <= 16) {
        using wrow_kn = void (*)(int, const uint8_t *, size_t, const int8_t *, const float *, float *,
                                 int, int);
        wrow_kn wkn = nullptr;
        switch (m - 8) {
            case 1: wkn = superroc_fp4_ls1_k_gemv_verify_two_waves<1>; break;
            case 2: wkn = superroc_fp4_ls1_k_gemv_verify_two_waves<2>; break;
            case 3: wkn = superroc_fp4_ls1_k_gemv_verify_two_waves<3>; break;
            case 4: wkn = superroc_fp4_ls1_k_gemv_verify_two_waves<4>; break;
            case 5: wkn = superroc_fp4_ls1_k_gemv_verify_two_waves<5>; break;
            case 6: wkn = superroc_fp4_ls1_k_gemv_verify_two_waves<6>; break;
            case 7: wkn = superroc_fp4_ls1_k_gemv_verify_two_waves<7>; break;
            case 8: wkn = superroc_fp4_ls1_k_gemv_verify_two_waves<8>; break;
            default: return SUPERROC_FP4_ERR_ARG;
        }
        const int npair = (n + 1) >> 1;
        const int grid = ls1_pair_groups(npair);
        wkn<<<(unsigned) grid, 64, 0, stream>>>(qtype, W, rb, xq, xd, y, k, n);
        return SUPERROC_FP4_OK;
    }
    if (m > 16 && m <= 32) {
        const int npair = (n + 1) >> 1;
        const auto grid = (unsigned) ls1_pair_groups(npair);
        const auto launch = [&]<int MB>() {
            if (m <= 24) {
                superroc_fp4_ls1_k_gemv_verify_waves<2, MB><<<grid, 96, 0, stream>>>(qtype, W, rb, xq, xd, y, k, n);
            } else {
                superroc_fp4_ls1_k_gemv_verify_waves<3, MB><<<grid, 128, 0, stream>>>(qtype, W, rb, xq, xd, y, k, n);
            }
        };
        switch (m - (m <= 24 ? 16 : 24)) {
            case 1: launch.template operator()<1>(); break;
            case 2: launch.template operator()<2>(); break;
            case 3: launch.template operator()<3>(); break;
            case 4: launch.template operator()<4>(); break;
            case 5: launch.template operator()<5>(); break;
            case 6: launch.template operator()<6>(); break;
            case 7: launch.template operator()<7>(); break;
            default: launch.template operator()<8>(); break;
        }
        return SUPERROC_FP4_OK;
    }
    static const bool fn80 = [] {
        const char* e = ::superroc::core::GetEnv("SUPERROC_FN_VERIFY80");
        return e && e[0] == '1' && !e[1];
    }();
    if (fn80 && k == 2560 && qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST &&
        rb == 1360 && n > 0 && n <= 16384 && !(n & 1) && m >= 2 && m <= 4) {
        const unsigned blocks = (n + 7) / 8;
        if (m == 2) fn_verify80<2><<<blocks, 128, 0, stream>>>(W, xq, xd, y, n);
        if (m == 3) fn_verify80<3><<<blocks, 128, 0, stream>>>(W, xq, xd, y, n);
        if (m == 4) fn_verify80<4><<<blocks, 128, 0, stream>>>(W, xq, xd, y, n);
        static const bool once = [] {
            fprintf(stderr, "FN_VERIFY80 width=2560 waves=4\n");
            return true;
        }();
        (void)once;
        return SUPERROC_FP4_OK;
    }
    row_kn kn = nullptr;
    switch (m) {
        case 2: kn = superroc_fp4_k_gemv_verify_mt<2>; break;
        case 3: kn = superroc_fp4_k_gemv_verify_mt<3>; break;
        case 4: kn = superroc_fp4_k_gemv_verify_mt<4>; break;
        case 5: kn = superroc_fp4_k_gemv_verify_mt<5>; break;
        case 6: kn = superroc_fp4_k_gemv_verify_mt<6>; break;
        case 7: kn = superroc_fp4_k_gemv_verify_mt<7>; break;
        case 8: kn = superroc_fp4_k_gemv_verify_mt<8>; break;
        default: return SUPERROC_FP4_ERR_ARG;
    }
    const int npair = (n + 1) >> 1;
    const int grid = ls1_pair_groups(npair);
    kn<<<(unsigned) grid, 32, 0, stream>>>(qtype, W, rb, xq, xd, y, k, n);
    return SUPERROC_FP4_OK;
}

// Super Roc QVO: quantize_x == false reuses the set's Q8 copy of x (the _xq
// entry point); it refuses unless that copy is of this x, m and k.
static int gemv_verify_m_impl(int qtype, const void * W, const float * x, float * y,
                              int k, int n, int m, hipStream_t stream, bool quantize_x) {
    // SUPERROC_FP4_FORCE_REFUSE=1 declines every
    // FP4 GEMV intercept (decode and verify alike) so the fallback paths
    // can be proven bit-identical. Off unless set.
    static const int force_refuse = [] {
        const char * e = ::superroc::core::GetEnv("SUPERROC_FP4_FORCE_REFUSE");
        return (e != nullptr && e[0] == '1') ? 1 : 0;
    }();
    if (force_refuse) return SUPERROC_FP4_ERR_ARG;
    if (W == nullptr || x == nullptr || y == nullptr || n <= 0 || k <= 0 || (k % 32) != 0 ||
        m < 2 || m > 32) {
        return SUPERROC_FP4_ERR_ARG;
    }
    if (qtype != SUPERROC_FP4_Q4_0_ROCMFP4 && qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST) return SUPERROC_FP4_ERR_ARG;
    const int set = superroc_fp4_slots_for_stream_at(stream, __func__, (long) k, false);
    if (set < 0) return set;  // Refused: the caller declines, never waits.
    int8_t * qv = nullptr;
    float * dv = nullptr;
    bool matrix = false;
    {
        SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
        std::lock_guard<std::mutex> lk(mgr.mu);
        SuperROCFp4SlotSet & S = mgr.sets[(size_t) set];
        const long long need = (long long) m * (long long) k;
        if (need > S.qv_cap || S.qv == nullptr || S.dv == nullptr) {
            static int warned = 0;
            const int cap = S.qv_cap;
            if (warned++ < 4) {
                fprintf(stderr, "VERIFY_M_SHORT set=%d need=%lld cap=%d\n", set, need, cap);
            }
            return SUPERROC_FP4_ERR_ARG;
        }
        if (!quantize_x && (S.vq_x != x || S.vq_m != m || S.vq_k != k)) {
            return SUPERROC_FP4_ERR_ARG;
        }
        qv = S.qv;
        dv = S.dv;
        // Two bundles of 16 rows at most; the last may be part empty.
        matrix = quantize_x ? check_matrix_takes(qtype, k, m) &&
                                  (long long) ((m + 15) / 16 * 16) * k <= S.qv_cap
                            : S.vq_matrix;
    }
    const size_t rb = superroc_fp4_row_bytes(qtype, k);
    if (rb == 0) return SUPERROC_FP4_ERR_ARG;
    if (quantize_x) {
        const int nb = (m * k) / 32;
        const int threads = 256;
        if (matrix) {
            superroc_fp4_k_check_quant<<<dim3((k / 32 + 15) / 16, (m + 15) / 16), threads, 0, stream>>>(
                x, qv, dv, k, m);
        } else {
            superroc_fp4_k_q8_1_quant<<<(nb + threads - 1) / threads, threads, 0, stream>>>(
                x, qv, dv, nb);
        }
        const int qrc = ls1_chk("verify quant");
        SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
        std::lock_guard<std::mutex> lk(mgr.mu);
        SuperROCFp4SlotSet & S = mgr.sets[(size_t) set];
        S.vq_x = qrc == SUPERROC_FP4_OK ? x : nullptr;
        S.vq_matrix = matrix;
        S.vq_m = m;
        S.vq_k = k;
        if (qrc != SUPERROC_FP4_OK) return SUPERROC_FP4_ERR_HIP;
    }
    if (matrix) {
        check_matrix_launch<true>(qtype, (const uint8_t *) W, rb, qv, dv, y, k, n, m, stream);
        return ls1_chk("verify gemv");
    }
    const int launched = ls1_launch_rows_q8(qtype, (const uint8_t *) W, rb, qv, dv, y, k, n, m, stream);
    if (launched != SUPERROC_FP4_OK) return launched;
    return ls1_chk("verify gemv");
}

extern "C" int superroc_fp4_gemv_verify_m(int qtype, const void * W, const float * x, float * y,
                                      int k, int n, int m, hipStream_t stream) {
    return gemv_verify_m_impl(qtype, W, x, y, k, n, m, stream, true);
}

extern "C" int superroc_fp4_gemv_verify_m_xq(int qtype, const void * W, const float * x, float * y,
                                         int k, int n, int m, hipStream_t stream) {
    return gemv_verify_m_impl(qtype, W, x, y, k, n, m, stream, false);
}

// The set's Q8 rows for a launch that writes the Q8_1 copy of x itself.
extern "C" int superroc_fp4_verify_xq_map(const float * x, int k, int m, int8_t ** xq, float ** xd,
                                          hipStream_t stream) {
    if (x == nullptr || xq == nullptr || xd == nullptr || k <= 0 || (k % 32) != 0 || m < 2 || m > 8) {
        return SUPERROC_FP4_ERR_ARG;
    }
    const int set = superroc_fp4_slots_for_stream_at(stream, __func__, (long) k, false);
    if (set < 0) return set;
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    std::lock_guard<std::mutex> lk(mgr.mu);
    SuperROCFp4SlotSet & S = mgr.sets[(size_t) set];
    if ((long long) m * (long long) k > S.qv_cap || S.qv == nullptr || S.dv == nullptr) {
        return SUPERROC_FP4_ERR_ARG;
    }
    S.vq_x = x;
    S.vq_matrix = false;
    S.vq_m = m;
    S.vq_k = k;
    *xq = S.qv;
    *xd = S.dv;
    return SUPERROC_FP4_OK;
}

// Strided-input/output verify GEMV. x holds m
// rows of k floats at stride x_stride; y holds m rows of n floats at stride
// y_stride. Same quant arithmetic (strided reads, contiguous slot writes)
// and same GEMV products/order (strided writes), so bit-identical to
// superroc_fp4_gemv_verify_m of the same floats, no staging launch.
static int gemv_verify_m_strided_impl(int qtype, const void* W,
                                      const float* x, int x_stride, float* y,
                                      int y_stride, int k, int n, int m,
                                      hipStream_t stream) {
  static const int force_refuse = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_FP4_FORCE_REFUSE");
    return (e != nullptr && e[0] == '1') ? 1 : 0;
  }();
  if (force_refuse) return SUPERROC_FP4_ERR_ARG;
  if (W == nullptr || x == nullptr || y == nullptr || n <= 0 || k <= 0 ||
      (k % 32) != 0 || m < 2 || m > 8 || x_stride < k || y_stride < n) {
    return SUPERROC_FP4_ERR_ARG;
  }
  if (qtype != SUPERROC_FP4_Q4_0_ROCMFP4 &&
      qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST)
    return SUPERROC_FP4_ERR_ARG;
  const int set =
      superroc_fp4_slots_for_stream_at(stream, __func__, (long)k, false);
  if (set < 0) return set;
  int8_t* qv = nullptr;
  float* dv = nullptr;
  {
    SuperROCFp4SlotMgr& mgr = superroc_fp4_slots_mgr();
    std::lock_guard<std::mutex> lk(mgr.mu);
    SuperROCFp4SlotSet& S = mgr.sets[(size_t)set];
    const long long need = (long long)m * (long long)k;
    if (need > S.qv_cap || S.qv == nullptr || S.dv == nullptr) {
      return SUPERROC_FP4_ERR_ARG;
    }
    qv = S.qv;
    dv = S.dv;
  }
  const size_t rb = superroc_fp4_row_bytes(qtype, k);
  if (rb == 0) return SUPERROC_FP4_ERR_ARG;
  const int nb = (m * k) / 32;
  const int threads = 256;
  superroc_fp4_k_q8_1_quant_strided<<<(nb + threads - 1) / threads, threads, 0,
                                      stream>>>(x, x_stride, qv, dv, m, k);
  int qrc = ls1_chk("verify quant strided");
  if (qrc != SUPERROC_FP4_OK) return SUPERROC_FP4_ERR_HIP;
  // Strided-y GEMV for m = 2..8.
  const int npair = (n + 1) >> 1;
  const int grid = ls1_pair_groups(npair);
  switch (m) {
    case 2:
      superroc_fp4_k_gemv_verify_mt_strided<2>
          <<<grid, 32, 0, stream>>>(qtype, (const uint8_t*)W, rb, qv, dv, y, k,
                                    n, y_stride);
      break;
    case 3:
      superroc_fp4_k_gemv_verify_mt_strided<3>
          <<<grid, 32, 0, stream>>>(qtype, (const uint8_t*)W, rb, qv, dv, y, k,
                                    n, y_stride);
      break;
    case 4:
      superroc_fp4_k_gemv_verify_mt_strided<4>
          <<<grid, 32, 0, stream>>>(qtype, (const uint8_t*)W, rb, qv, dv, y, k,
                                    n, y_stride);
      break;
    case 5:
      superroc_fp4_k_gemv_verify_mt_strided<5>
          <<<grid, 32, 0, stream>>>(qtype, (const uint8_t*)W, rb, qv, dv, y, k,
                                    n, y_stride);
      break;
    case 6:
      superroc_fp4_k_gemv_verify_mt_strided<6>
          <<<grid, 32, 0, stream>>>(qtype, (const uint8_t*)W, rb, qv, dv, y, k,
                                    n, y_stride);
      break;
    case 7:
      superroc_fp4_k_gemv_verify_mt_strided<7>
          <<<grid, 32, 0, stream>>>(qtype, (const uint8_t*)W, rb, qv, dv, y, k,
                                    n, y_stride);
      break;
    case 8:
      superroc_fp4_k_gemv_verify_mt_strided<8>
          <<<grid, 32, 0, stream>>>(qtype, (const uint8_t*)W, rb, qv, dv, y, k,
                                    n, y_stride);
      break;
    default:
      return SUPERROC_FP4_ERR_ARG;
  }
  return ls1_chk("verify gemv strided");
}

extern "C" int superroc_fp4_gemv_verify_m_strided(
    int qtype, const void* W, const float* x, int x_stride, float* y,
    int y_stride, int k, int n, int m, hipStream_t stream) {
  return gemv_verify_m_strided_impl(qtype, W, x, x_stride, y, y_stride, k, n, m,
                                    stream);
}

// Strided-output verify_m_q. xq/xd are the
// contiguous [m][k] fold buffers; y holds m rows of n floats at stride
// y_stride. Same GEMV products/order as verify_m_q, no staging launch.
extern "C" int superroc_fp4_gemv_verify_m_q_strided(
    int qtype, const void* W, const int8_t* xq, const float* xd, float* y,
    int y_stride, int k, int n, int m, hipStream_t stream) {
  static const int force_refuse = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_FP4_FORCE_REFUSE");
    return (e != nullptr && e[0] == '1') ? 1 : 0;
  }();
  if (force_refuse) return SUPERROC_FP4_ERR_ARG;
  if (W == nullptr || xq == nullptr || xd == nullptr || y == nullptr || n <= 0 ||
      k <= 0 || (k % 32) != 0 || m < 2 || m > 8 || y_stride < n) {
    return SUPERROC_FP4_ERR_ARG;
  }
  if (qtype != SUPERROC_FP4_Q4_0_ROCMFP4 &&
      qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST)
    return SUPERROC_FP4_ERR_ARG;
  const size_t rb = superroc_fp4_row_bytes(qtype, k);
  if (rb == 0) return SUPERROC_FP4_ERR_ARG;
  const int npair = (n + 1) >> 1;
  const int grid = ls1_pair_groups(npair);
  switch (m) {
    case 2:
      superroc_fp4_k_gemv_verify_mt_strided<2>
          <<<grid, 32, 0, stream>>>(qtype, (const uint8_t*)W, rb, xq, xd, y, k,
                                    n, y_stride);
      break;
    case 3:
      superroc_fp4_k_gemv_verify_mt_strided<3>
          <<<grid, 32, 0, stream>>>(qtype, (const uint8_t*)W, rb, xq, xd, y, k,
                                    n, y_stride);
      break;
    case 4:
      superroc_fp4_k_gemv_verify_mt_strided<4>
          <<<grid, 32, 0, stream>>>(qtype, (const uint8_t*)W, rb, xq, xd, y, k,
                                    n, y_stride);
      break;
    case 5:
      superroc_fp4_k_gemv_verify_mt_strided<5>
          <<<grid, 32, 0, stream>>>(qtype, (const uint8_t*)W, rb, xq, xd, y, k,
                                    n, y_stride);
      break;
    case 6:
      superroc_fp4_k_gemv_verify_mt_strided<6>
          <<<grid, 32, 0, stream>>>(qtype, (const uint8_t*)W, rb, xq, xd, y, k,
                                    n, y_stride);
      break;
    case 7:
      superroc_fp4_k_gemv_verify_mt_strided<7>
          <<<grid, 32, 0, stream>>>(qtype, (const uint8_t*)W, rb, xq, xd, y, k,
                                    n, y_stride);
      break;
    case 8:
      superroc_fp4_k_gemv_verify_mt_strided<8>
          <<<grid, 32, 0, stream>>>(qtype, (const uint8_t*)W, rb, xq, xd, y, k,
                                    n, y_stride);
      break;
    default:
      return SUPERROC_FP4_ERR_ARG;
  }
  return ls1_chk("verify gemv q strided");
}

// Up to 6 independent rows-verify GEMVs in
// one launch. Block (i, pair) is exactly what superroc_fp4_k_gemv_verify_mt<M>
// block pair does for that matrix (same ls1_wave_walk2 call, same sums, same
// contract(off)); a block finds its matrix by subtracting the pair counts
// ((n + 1) >> 1 each, scalar compares, at most 6). The type stays a run-time
// value as in verify_mt. y_stride lets one member write a strided rows
// target directly.
template <int M>
__global__ void superroc_fp4_k_gemv_verify_list(
    int count, superroc_fp4_verify_list_item i0,
    superroc_fp4_verify_list_item i1, superroc_fp4_verify_list_item i2,
    superroc_fp4_verify_list_item i3, superroc_fp4_verify_list_item i4,
    superroc_fp4_verify_list_item i5) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  int local = (int)blockIdx.x;
  superroc_fp4_verify_list_item it = i0;
  if (count > 1 && local >= ((i0.n + 1) >> 1)) {
    local -= (i0.n + 1) >> 1;
    it = i1;
    if (count > 2 && local >= ((i1.n + 1) >> 1)) {
      local -= (i1.n + 1) >> 1;
      it = i2;
      if (count > 3 && local >= ((i2.n + 1) >> 1)) {
        local -= (i2.n + 1) >> 1;
        it = i3;
        if (count > 4 && local >= ((i3.n + 1) >> 1)) {
          local -= (i3.n + 1) >> 1;
          it = i4;
          if (count > 5 && local >= ((i4.n + 1) >> 1)) {
            local -= (i4.n + 1) >> 1;
            it = i5;
          }
        }
      }
    }
  }
  if (local < 0 || local >= ((it.n + 1) >> 1)) {
    return;
  }
  const int tsz = superroc_fp4_type_size(it.qtype);
  const int nblk = it.k >> 5;
  const int lane = (int)threadIdx.x;
  float even0[M];
  float even1[M];
  float odd0[M];
  float odd1[M];
#pragma unroll
  for (int t = 0; t < M; ++t) {
    even0[t] = 0.f;
    even1[t] = 0.f;
    odd0[t] = 0.f;
    odd1[t] = 0.f;
  }
  const uint8_t* W = (const uint8_t*)it.w;
  if constexpr (M <= 6) {
    const int npair = it.n >> 1;
    if (local < npair) {
      const int row0 = local << 1;
      const int row1 = row0 + 1;
      const uint8_t* w0 = W + (size_t)row0 * (size_t)it.row_bytes;
      ls1_wave_walk2<M>(it.qtype, w0, w0 + it.row_bytes, true, it.xq, it.xd,
                        it.k, nblk, tsz, lane, even0, even1, odd0, odd1);
#pragma unroll
      for (int t = 0; t < M; ++t) {
        const float r0 =
            (0.f + ls1_lane0_sum(even0[t])) + ls1_lane0_sum(odd0[t]);
        if (lane == 0) {
          it.y[(size_t)t * (size_t)it.y_stride + (size_t)row0] = r0;
        }
        const float r1 =
            (0.f + ls1_lane0_sum(even1[t])) + ls1_lane0_sum(odd1[t]);
        if (lane == 0) {
          it.y[(size_t)t * (size_t)it.y_stride + (size_t)row1] = r1;
        }
      }
    } else if ((it.n & 1) != 0) {
      const int row0 = npair << 1;
      const uint8_t* w0 = W + (size_t)row0 * (size_t)it.row_bytes;
      ls1_wave_walk2<M>(it.qtype, w0, w0, false, it.xq, it.xd, it.k, nblk, tsz,
                        lane, even0, even1, odd0, odd1);
#pragma unroll
      for (int t = 0; t < M; ++t) {
        const float r0 =
            (0.f + ls1_lane0_sum(even0[t])) + ls1_lane0_sum(odd0[t]);
        if (lane == 0) {
          it.y[(size_t)t * (size_t)it.y_stride + (size_t)row0] = r0;
        }
      }
    }
  } else {
    const int row0 = local << 1;
    const int row1 = row0 + 1;
    const uint8_t* w0 = W + (size_t)row0 * (size_t)it.row_bytes;
    const bool has1 = row1 < it.n;
    ls1_wave_walk2<M>(it.qtype, w0, has1 ? w0 + it.row_bytes : w0, has1, it.xq,
                      it.xd, it.k, nblk, tsz, lane, even0, even1, odd0, odd1);
#pragma unroll
    for (int t = 0; t < M; ++t) {
      const float r0 =
          (0.f + ls1_lane0_sum(even0[t])) + ls1_lane0_sum(odd0[t]);
      if (lane == 0) {
        it.y[(size_t)t * (size_t)it.y_stride + (size_t)row0] = r0;
      }
      if (row1 < it.n) {
        const float r1 =
            (0.f + ls1_lane0_sum(even1[t])) + ls1_lane0_sum(odd1[t]);
        if (lane == 0) {
          it.y[(size_t)t * (size_t)it.y_stride + (size_t)row1] = r1;
        }
      }
    }
  }
}

extern "C" int superroc_fp4_gemv_verify_list_q(
    int count, const superroc_fp4_verify_list_item* items, int m,
    hipStream_t stream) {
  if (items == nullptr || count < 1 || count > 6 || m < 1 || m > 8) {
    return SUPERROC_FP4_ERR_ARG;
  }
  superroc_fp4_verify_list_item dev[6];
  memset(dev, 0, sizeof(dev));
  int grid = 0;
  for (int i = 0; i < count; ++i) {
    const superroc_fp4_verify_list_item src = items[i];
    if (src.w == nullptr || src.xq == nullptr || src.xd == nullptr ||
        src.y == nullptr || src.n <= 0 || src.k <= 0 || (src.k % 32) != 0 ||
        src.y_stride < src.n ||
        (src.qtype != SUPERROC_FP4_Q4_0_ROCMFP4 &&
         src.qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST)) {
      return SUPERROC_FP4_ERR_ARG;
    }
    const size_t rb = superroc_fp4_row_bytes(src.qtype, src.k);
    if (rb == 0) return SUPERROC_FP4_ERR_ARG;
    const int pairs = (src.n + 1) >> 1;
    if (pairs > SUPERROC_FP4_LS1_GEMV_WIDE_MAX) return SUPERROC_FP4_ERR_ARG;
    if (grid > INT_MAX - pairs) return SUPERROC_FP4_ERR_ARG;
    dev[i] = src;
    dev[i].row_bytes = (unsigned long long)rb;
    grid += pairs;
  }
  switch (m) {
    case 1:
      superroc_fp4_k_gemv_verify_list<1><<<grid, 32, 0, stream>>>(
          count, dev[0], dev[1], dev[2], dev[3], dev[4], dev[5]);
      break;
    case 2:
      superroc_fp4_k_gemv_verify_list<2><<<grid, 32, 0, stream>>>(
          count, dev[0], dev[1], dev[2], dev[3], dev[4], dev[5]);
      break;
    case 3:
      superroc_fp4_k_gemv_verify_list<3><<<grid, 32, 0, stream>>>(
          count, dev[0], dev[1], dev[2], dev[3], dev[4], dev[5]);
      break;
    case 4:
      superroc_fp4_k_gemv_verify_list<4><<<grid, 32, 0, stream>>>(
          count, dev[0], dev[1], dev[2], dev[3], dev[4], dev[5]);
      break;
    case 5:
      superroc_fp4_k_gemv_verify_list<5><<<grid, 32, 0, stream>>>(
          count, dev[0], dev[1], dev[2], dev[3], dev[4], dev[5]);
      break;
    case 6:
      superroc_fp4_k_gemv_verify_list<6><<<grid, 32, 0, stream>>>(
          count, dev[0], dev[1], dev[2], dev[3], dev[4], dev[5]);
      break;
    case 7:
      superroc_fp4_k_gemv_verify_list<7><<<grid, 32, 0, stream>>>(
          count, dev[0], dev[1], dev[2], dev[3], dev[4], dev[5]);
      break;
    case 8:
      superroc_fp4_k_gemv_verify_list<8><<<grid, 32, 0, stream>>>(
          count, dev[0], dev[1], dev[2], dev[3], dev[4], dev[5]);
      break;
    default:
      return SUPERROC_FP4_ERR_ARG;
  }
  return ls1_chk("verify gemv list");
}

// rows fold: the verify_m GEMV against a caller-held Q8_1 copy. Same
// ls1 rows kernels verify_m runs, so bit-identical to verify_m of the same
// floats; no quantisation launch and no slot/vq state.
extern "C" int superroc_fp4_gemv_verify_m_q(int qtype, const void * W, const int8_t * xq,
                                            const float * xd, float * y,
                                            int k, int n, int m, hipStream_t stream) {
    static const int force_refuse = [] {
        const char * e = ::superroc::core::GetEnv("SUPERROC_FP4_FORCE_REFUSE");
        return (e != nullptr && e[0] == '1') ? 1 : 0;
    }();
    if (force_refuse) return SUPERROC_FP4_ERR_ARG;
    if (W == nullptr || xq == nullptr || xd == nullptr || y == nullptr || n <= 0 || k <= 0 ||
        (k % 32) != 0 || m < 2 || m > 16) {
        return SUPERROC_FP4_ERR_ARG;
    }
    if (qtype != SUPERROC_FP4_Q4_0_ROCMFP4 && qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST) return SUPERROC_FP4_ERR_ARG;
    const size_t rb = superroc_fp4_row_bytes(qtype, k);
    if (rb == 0) return SUPERROC_FP4_ERR_ARG;
    const int launched = ls1_launch_rows_q8(qtype, (const uint8_t *) W, rb, xq, xd, y, k, n, m, stream);
    if (launched != SUPERROC_FP4_OK) return launched;
    return ls1_chk("verify gemv q");
}

// ---------------------------------------------------------------------------
// Slot-set ownership API. See the header for the contract.
// (SUPERROC_FP4_LS1_MAX_SETS lives above the manager: the resolver needs it.)
// ---------------------------------------------------------------------------

extern "C" int superroc_fp4_slot_sets_configure(int n) {
    // Pre-sizing, never a refusal. Ensures at least n sets exist so
    // a server's sessions never grow one by one; grows only, so existing
    // owners keep their indices (never renumbers) and repeating with any n
    // is a no-op that still returns OK.
    if (n < 1) n = 1;
    if (n > SUPERROC_FP4_LS1_MAX_SETS) n = SUPERROC_FP4_LS1_MAX_SETS;
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    std::lock_guard<std::mutex> lk(mgr.mu);
    if (mgr.sets.size() < (size_t) n) {
        mgr.sets.resize((size_t) n);
        mgr.busy.resize((size_t) n, 0);
    }
    mgr.configured = true;
    return SUPERROC_FP4_OK;
}

extern "C" int superroc_fp4_slot_sets_count(void) {
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    std::lock_guard<std::mutex> lk(mgr.mu);
    return (int) mgr.sets.size();
}

extern "C" int superroc_fp4_slot_stream_attach(hipStream_t stream) {
    return superroc_fp4_slots_for_stream_at(stream, __func__, 0, false);
}

extern "C" int superroc_fp4_slot_stream_attach_at(hipStream_t stream, const char * func, long width) {
    return superroc_fp4_slots_for_stream_at(stream, func, width, false);
}

extern "C" int superroc_fp4_slot_stream_attach_grow(hipStream_t stream, const char * func, long width) {
    return superroc_fp4_slots_for_stream_at(stream, func, width, true);
}

extern "C" int superroc_fp4_slot_stream_attach_wait(hipStream_t stream) {
    return superroc_fp4_slots_for_stream_wait(stream);
}

// A helper stream of a session uses that session's set. The
// owner must already be attached (sessions pre-attach at load); the helper
// must not own a set of its own, and the owner must not itself be aliased
// (one hop only). Idempotent for the same pair. Returns the owner's set.
extern "C" int superroc_fp4_slot_stream_alias(hipStream_t helper, hipStream_t owner) {
    if (helper == nullptr || owner == nullptr || helper == owner) {
        return SUPERROC_FP4_ERR_ARG;
    }
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    std::lock_guard<std::mutex> lk(mgr.mu);
    const std::map<hipStream_t, int>::const_iterator own = mgr.stream_set.find(owner);
    if (own == mgr.stream_set.end()) {
        return SUPERROC_FP4_ERR_ARG;
    }
    const std::map<hipStream_t, hipStream_t>::const_iterator chained = mgr.alias.find(owner);
    if (chained != mgr.alias.end()) {
        return SUPERROC_FP4_ERR_ARG;
    }
    const std::map<hipStream_t, int>::const_iterator hs = mgr.stream_set.find(helper);
    if (hs != mgr.stream_set.end() && hs->second != own->second) {
        return SUPERROC_FP4_ERR_ARG;
    }
    const std::map<hipStream_t, hipStream_t>::const_iterator ha = mgr.alias.find(helper);
    if (ha != mgr.alias.end() && ha->second != owner) {
        return SUPERROC_FP4_ERR_ARG;
    }
    mgr.alias[helper] = owner;
    return own->second;
}

extern "C" int superroc_fp4_slot_stream_detach(hipStream_t stream) {
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    bool erased = false;
    {
        std::lock_guard<std::mutex> lk(mgr.mu);
        const std::map<hipStream_t, int>::iterator it = mgr.stream_set.find(stream);
        if (it != mgr.stream_set.end()) {
            mgr.busy[(size_t) it->second] = 0;
            mgr.stream_set.erase(it);
            erased = true;
        }
        // A destroyed executor detaches its stream AND its
        // aliases, both directions, so no destroyed handle stays in the map
        // (HIP may reuse the address for a later stream).
        if (mgr.alias.erase(stream) != 0) {
            erased = true;
        }
        for (std::map<hipStream_t, hipStream_t>::iterator al = mgr.alias.begin();
             al != mgr.alias.end();) {
            if (al->second == stream) {
                mgr.alias.erase(al++);
                erased = true;
            } else {
                ++al;
            }
        }
        mgr.warned.erase(stream);
    }
    if (!erased) return SUPERROC_FP4_ERR_ARG;
    mgr.cv.notify_all();
    return SUPERROC_FP4_OK;
}

extern "C" unsigned long superroc_fp4_slot_alloc_count(void) {
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    std::lock_guard<std::mutex> lk(mgr.mu);
    return mgr.alloc_count;
}

extern "C" void superroc_fp4_slot_count_alloc(void) {
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    std::lock_guard<std::mutex> lk(mgr.mu);
    mgr.alloc_count++;
}

extern "C" unsigned long superroc_fp4_slot_wait_count(void) {
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    std::lock_guard<std::mutex> lk(mgr.mu);
    return mgr.wait_count;
}

extern "C" unsigned long superroc_fp4_slot_wait_us(void) {
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    std::lock_guard<std::mutex> lk(mgr.mu);
    return mgr.wait_us;
}

extern "C" unsigned long superroc_fp4_slot_refuse_count(void) {
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    std::lock_guard<std::mutex> lk(mgr.mu);
    return mgr.refuse_count;
}

extern "C" int superroc_fp4_slot_debug_map_size(void) {
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    std::lock_guard<std::mutex> lk(mgr.mu);
    return (int) mgr.stream_set.size();
}

extern "C" int superroc_fp4_slot_debug_alias_size(void) {
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    std::lock_guard<std::mutex> lk(mgr.mu);
    return (int) mgr.alias.size();
}

// Pre-grow every set's five Q8 slots plus the verify pair, launching the same
// quant kernel warmup always launched. Runs at load, outside any capture.
extern "C" int superroc_fp4_slots_warm_q8(int k, hipStream_t stream) {
    if (k <= 0 || (k % 32) != 0) return SUPERROC_FP4_ERR_ARG;
    // The verify GEMV quantises m<=32 rows into a buffer grown here,
    // at load, so a captured step never hipMallocs. A reserve failure is
    // ignored exactly as before: the verify call falls back per call with
    // VERIFY_M_SHORT, while the warmed slots still serve.
    if (k <= INT_MAX / 32) {
        (void) superroc_fp4_verify_m_reserve(k * 32);
    }
    float * zeros = nullptr;
    if (hipMalloc(&zeros, (size_t) k * sizeof(float)) != hipSuccess) {
        return SUPERROC_FP4_ERR_HIP;
    }
    if (hipMemset(zeros, 0, (size_t) k * sizeof(float)) != hipSuccess) {
        (void) hipFree(zeros);
        return SUPERROC_FP4_ERR_HIP;
    }
    int rc = SUPERROC_FP4_OK;
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    int nsets = 0;
    {
        std::lock_guard<std::mutex> lk(mgr.mu);
        nsets = (int) mgr.sets.size();
    }
    for (int s = 0; s < nsets && rc == SUPERROC_FP4_OK; ++s) {
        for (int slot = 0; slot < SUPERROC_FP4_LS1_NSLOT && rc == SUPERROC_FP4_OK; ++slot) {
            int8_t * qs = nullptr;
            float * ds = nullptr;
            rc = superroc_fp4_slots_grow_q8(s, slot, k, stream, &qs, &ds);
            if (rc != SUPERROC_FP4_OK) break;
            const int nb = k / 32;
            const int threads = 256;
            const int blocks = (nb + threads - 1) / threads;
            superroc_fp4_k_q8_1_quant<<<blocks, threads, 0, stream>>>(zeros, qs, ds, nb);
            rc = ls1_chk("slot warm quant");
        }
    }
    if (rc == SUPERROC_FP4_OK && hipStreamSynchronize(stream) != hipSuccess) {
        rc = SUPERROC_FP4_ERR_HIP;
    }
    (void) hipFree(zeros);
    return rc;
}

// Pre-grow every set's single-token and small-m MoE scratch plus the m-pair.
// Zero sizes are a no-op (dense models have no experts). Alloc-only: the
// kernels fill hs on first use, exactly as the lazy path did.
extern "C" int superroc_fp4_slots_warm_moe(int hs_elems, int hs_m_elems, int m_total) {
    if (hs_elems < 0 || hs_m_elems < 0 || m_total < 0) return SUPERROC_FP4_ERR_ARG;
    if ((m_total % 32) != 0) return SUPERROC_FP4_ERR_ARG;
    SuperROCFp4SlotMgr & mgr = superroc_fp4_slots_mgr();
    int nsets = 0;
    {
        std::lock_guard<std::mutex> lk(mgr.mu);
        nsets = (int) mgr.sets.size();
    }
    for (int s = 0; s < nsets; ++s) {
        if (hs_elems > 0) {
            float * hs = nullptr;
            int * mrc = nullptr;
            const int rc = superroc_fp4_slots_grow_hs(s, (size_t) hs_elems, nullptr, &hs, &mrc);
            if (rc != SUPERROC_FP4_OK) return rc;
        }
        if (hs_m_elems > 0) {
            float * hs = nullptr;
            int * mrc = nullptr;
            const int rc = superroc_fp4_slots_grow_hsm(s, (size_t) hs_m_elems, nullptr, &hs, &mrc);
            if (rc != SUPERROC_FP4_OK) return rc;
        }
        if (m_total > 0) {
            int8_t * qs = nullptr;
            float * ds = nullptr;
            const int rc = superroc_fp4_slots_grow_q8m(s, m_total, nullptr, &qs, &ds);
            if (rc != SUPERROC_FP4_OK) return rc;
        }
    }
    return SUPERROC_FP4_OK;
}


// ---------------------------------------------------------------------------
// Compact draft head. A narrow copy of the draft head (rows x r, r << k) ranks
// every row; only the best `count` rows are then scored exactly, with the same
// arithmetic as superroc_fp4_k_gemv_wide_q8_gs / _cta64, and every other row
// is -infinity. With count == rows the result is the full head's, bit for bit.
// ---------------------------------------------------------------------------

// Approximate scores: one group of G lanes per row, one 32-value block per lane.
// Also writes -infinity to fill[row] (the logits the exact pass fills in).
// Block 0 also clears the selection state the next kernels accumulate into.
template <int G>
__global__ void superroc_fp4_k_compact_scores(int qtype, const uint8_t * W, size_t row_bytes,
                                              const int8_t * xq, const float * xd,
                                              float * y, float * fill, int k, int n,
                                              unsigned * sel) {
    if (blockIdx.x == 0) {
        for (int i = (int) threadIdx.x; i < SUPERROC_FP4_COMPACT_SEL_WORDS; i += (int) blockDim.x) {
            sel[i] = 0u;
        }
    }
    const int lane = (int) (threadIdx.x % G);
    const int row = (int) ((blockIdx.x * blockDim.x + threadIdx.x) / G);
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k / 32;
    float s = 0.f;
    if (row < n) {
        const uint8_t * w = W + (size_t) row * row_bytes;
        for (int qb = lane; qb < nblk; qb += G) {
            s += ls1_dot_fp4_blk32_q8(qtype, w + (size_t) qb * (size_t) tsz,
                                      xq + (size_t) qb * 32, xd[qb]);
        }
    }
#pragma unroll
    for (int off = G / 2; off > 0; off >>= 1) {
        s += __shfl_xor(s, off, G);
    }
    if (row < n && lane == 0) {
        y[row] = s;
        fill[row] = __uint_as_float(0xff800000u);
    }
}

__device__ __forceinline__ unsigned compact_key(float v) {
    const unsigned u = __float_as_uint(v);
    return u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
}

// Threshold select over all CUs. State words: [0, 2048) level-1 histogram of
// key >> 21, [2048, 4096) level-2 histogram of (key >> 10) & 2047 inside the
// level-1 cut bin, then b1, rows still needed in b1, the 22-bit edge and the
// list length. Every row whose key is at or above the edge is listed: at least
// `count` rows, a superset of the best `count`, and the same set every run
// (the list order follows the atomics; only the set reaches the logits).
__global__ void __launch_bounds__(256) superroc_fp4_k_compact_hist(const float * s, int n,
                                                                   unsigned * sel, int level) {
    __shared__ unsigned h[2048];
    for (int i = (int) threadIdx.x; i < 2048; i += (int) blockDim.x) {
        h[i] = 0u;
    }
    __syncthreads();
    const unsigned b1 = level ? sel[4096] : 0u;
    for (int i = (int) (blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += (int) (gridDim.x * blockDim.x)) {
        const unsigned key = compact_key(s[i]);
        if (level == 0) {
            atomicAdd(&h[key >> 21], 1u);
        } else if ((key >> 21) == b1) {
            atomicAdd(&h[(key >> 10) & 2047u], 1u);
        }
    }
    __syncthreads();
    unsigned * g = sel + (level ? 2048 : 0);
    for (int i = (int) threadIdx.x; i < 2048; i += (int) blockDim.x) {
        if (h[i] != 0u) {
            atomicAdd(&g[i], h[i]);
        }
    }
}

// One CTA: the bin holding the need-th largest key, scanning from the top.
__global__ void __launch_bounds__(1024) superroc_fp4_k_compact_cut(unsigned * sel, int count,
                                                                  int level) {
    __shared__ unsigned scan[1024];
    const int t = (int) threadIdx.x;
    const unsigned * h = sel + (level ? 2048 : 0);
    const unsigned need = level ? sel[4097] : (unsigned) count;
    const int hi = 2047 - 2 * t;
    const unsigned own = h[hi] + h[hi - 1];
    scan[t] = own;
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        const unsigned v = t >= off ? scan[t - off] : 0u;
        __syncthreads();
        scan[t] += v;
        __syncthreads();
    }
    const unsigned above = scan[t] - own;
    if (above < need && above + own >= need) {
        const bool top = above + h[hi] >= need;
        const unsigned b = (unsigned) (top ? hi : hi - 1);
        const unsigned rem = need - above - (top ? 0u : h[hi]);
        if (level == 0) {
            sel[4096] = b;
            sel[4097] = rem;
        } else {
            sel[4098] = (sel[4096] << 21) | (b << 10);
        }
    }
}

__global__ void __launch_bounds__(256) superroc_fp4_k_compact_collect(const float * s, int n,
                                                                      unsigned * sel, int cap,
                                                                      int * ids) {
    const unsigned edge = sel[4098];
    for (int i = (int) (blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += (int) (gridDim.x * blockDim.x)) {
        if (compact_key(s[i]) >= edge) {
            const unsigned j = atomicAdd(&sel[4099], 1u);
            if (j < (unsigned) cap) {
                ids[j] = i;
            }
        }
    }
}

// y[ids[b]] = row ids[b] of W against the Q8_1 activation: the cta64 body.
__global__ void superroc_fp4_k_gemv_q8_listed(int qtype, const uint8_t * W, size_t row_bytes,
                                              const int8_t * xq, const float * xd,
                                              const int * ids, float * y, int k,
                                              const unsigned * listed) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (listed != nullptr && blockIdx.x >= *listed) {
        return;
    }
    const int row = ids[blockIdx.x];
    const uint8_t * w = W + (size_t) row * row_bytes;
    const int tsz = superroc_fp4_type_size(qtype);
    const int nblk = k / 32;
    __shared__ float red[32];

    float s = 0.f;
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        s += ls1_dot_fp4_blk32_q8(qtype, w + (size_t) qb * (size_t) tsz,
                                  xq + (size_t) qb * 32, xd[qb]);
    }
    s = ls1_block_sum(s, red);
    if (threadIdx.x == 0) {
        y[row] = s;
    }
}

extern "C" int superroc_fp4_compact_logits(int qtype, const void * head, const void * compact,
                                           const float * x, const float * z, int k, int r,
                                           int rows, int count, int8_t * xq, float * xd,
                                           int8_t * zq, float * zd, float * scores, int * ids,
                                           float * logits, hipStream_t stream) {
    if (!head || !compact || !x || !z || !xq || !xd || !zq || !zd || !scores || !ids || !logits)
        return SUPERROC_FP4_ERR_ARG;
    if (qtype != SUPERROC_FP4_Q4_0_ROCMFP4 && qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST)
        return SUPERROC_FP4_ERR_ARG;
    if (k <= 0 || k % 32 || r <= 0 || r % 32 || r > 32 * 32 || rows <= 0 || count < 1 ||
        count > rows)
        return SUPERROC_FP4_ERR_ARG;
    const size_t rb = superroc_fp4_row_bytes(qtype, k);
    // In-place coarse draft view reads the leading r coordinates of each
    // full row. Reuse the exact Q8 blocks for the listed-row second pass.
    const bool view = head == compact && x == z && xq == zq && xd == zd;
    if (view && (qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST || r > k))
        return SUPERROC_FP4_ERR_ARG;
    const size_t crb = view ? rb : superroc_fp4_row_bytes(SUPERROC_FP4_Q4_0_ROCMFP4_FAST, r);
    const int nblk = r / 32;
    int rc = superroc_fp4_quant_to(z, 1, view ? k : r, zq, zd, stream);
    if (rc != SUPERROC_FP4_OK) return rc;
    const auto * cw = (const uint8_t *) compact;
    auto * sel = reinterpret_cast<unsigned *>(ids);
    int * list = ids + SUPERROC_FP4_COMPACT_SEL_WORDS;
    const int cap = SUPERROC_FP4_COMPACT_CAP(rows, count);
    if (nblk <= 8) {
        superroc_fp4_k_compact_scores<8><<<(rows + 31) / 32, 256, 0, stream>>>(
            SUPERROC_FP4_Q4_0_ROCMFP4_FAST, cw, crb, zq, zd, scores, logits, r, rows, sel);
    } else if (nblk <= 16) {
        superroc_fp4_k_compact_scores<16><<<(rows + 15) / 16, 256, 0, stream>>>(
            SUPERROC_FP4_Q4_0_ROCMFP4_FAST, cw, crb, zq, zd, scores, logits, r, rows, sel);
    } else {
        superroc_fp4_k_compact_scores<32><<<(rows + 7) / 8, 256, 0, stream>>>(
            SUPERROC_FP4_Q4_0_ROCMFP4_FAST, cw, crb, zq, zd, scores, logits, r, rows, sel);
    }
    const int grid = (rows + 1023) / 1024 < 160 ? (rows + 1023) / 1024 : 160;
    superroc_fp4_k_compact_hist<<<grid, 256, 0, stream>>>(scores, rows, sel, 0);
    superroc_fp4_k_compact_cut<<<1, 1024, 0, stream>>>(sel, count, 0);
    superroc_fp4_k_compact_hist<<<grid, 256, 0, stream>>>(scores, rows, sel, 1);
    superroc_fp4_k_compact_cut<<<1, 1024, 0, stream>>>(sel, count, 1);
    superroc_fp4_k_compact_collect<<<grid, 256, 0, stream>>>(scores, rows, sel, cap, list);
    if (!view) rc = superroc_fp4_quant_to(x, 1, k, xq, xd, stream);
    if (rc != SUPERROC_FP4_OK) return rc;
    superroc_fp4_k_gemv_q8_listed<<<cap, 64, 0, stream>>>(qtype, (const uint8_t *) head, rb, xq,
                                                          xd, list, logits, k, sel + 4099);
    return ls1_chk("compact draft logits");
}

}  // namespace superroc_fp4_ks
