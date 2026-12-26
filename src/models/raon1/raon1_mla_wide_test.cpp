// raon1_mla_wide_test -- gate and micro-benchmark for ling3's WIDE split-K
// attention partial (mla_attn_splitk(_m)(..., wide_heads = 1)), the path
// behind SUPERROC_RAON1_MLA_WIDE=1 for Raon-1 mini's 40 heads.
//
//   bits   (default) one workgroup for all 40 heads (320 threads) against the
//          kernel the switch replaces, at the real shapes (n_pos 2048 / 8192 /
//          32768, slice 1024 / 512 / 256 / 64):
//            m 2 / 4 (the verify chunk; the grouped kernel otherwise): the
//            part_m / part_l / part_acc buffers and the reduce's `out` must be
//            BYTE-IDENTICAL (memcmp of the used slots; no tolerance). The gate.
//            m 1 (the decode step; the head-shared kernel otherwise): the two
//            kernels sum each position in a different order, so the values
//            are MEASURED, not gated: the max relative difference (against the
//            largest value of each tensor) is printed, measured ~1e-6, and
//            only a difference above 1e-4 fails.
//   bench  hipEvent time of the whole mla_attn_splitk_m call (per-row prep +
//          partial + reduce) for the grouped and wide launches and the
//          slice-target sweep (k_slices * m ~ 120 / 240 / 480 workgroups),
//          at n_pos 2048 / 8192 and m 1 / 2 / 4. Prints grid/threads/slices.
//   one    `one <n_pos> <m> <wide> <slice> <reps>`: a single config, for a
//          rocprofv3 --kernel-trace --stats run of just its partial and
//          reduce kernels.
//
// Synthetic tensors at the model's real shapes; no GGUF needed. Run on an
// otherwise idle GPU.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/models/ling3/kernels/ling3_mla.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

int g_fail = 0;
unsigned g_state = 20261130u;

unsigned Rnd() {
  g_state = g_state * 1664525u + 1013904223u;
  return g_state;
}

float Frnd(float lo, float hi) {
  return lo + (hi - lo) * ((float)(Rnd() & 0xffff) / 65535.0f);
}

#define HIPCK(expr)                                                       \
  do {                                                                    \
    hipError_t e_ = (expr);                                               \
    if (e_ != hipSuccess) {                                               \
      std::fprintf(stderr, "HIP %s: %s\n", #expr, hipGetErrorString(e_)); \
      std::exit(9);                                                       \
    }                                                                     \
  } while (0)

void* DevAlloc(std::size_t bytes) {
  void* p = nullptr;
  HIPCK(hipMalloc(&p, bytes + 64));
  return p;
}

/// The tensors one call touches, all preallocated so nothing but the kernel
/// launches happens inside a timed region.
struct Scratch {
  float* q = nullptr;  // [m_max][q_dim]
  float* kv_a =
      nullptr;  // [m_max][kv_a] (views only; unused by the m-row kernel)
  float* gate = nullptr;    // [m_max][n_head]
  float* q_abs = nullptr;   // [m_max][n_head][kv]
  float* part_m = nullptr;  // [m_max][n_head][slots]
  float* part_l = nullptr;
  float* part_acc = nullptr;  // [m_max][n_head][slots][kv]
  float* out = nullptr;       // [m_max][o_dim]
};

int g_heads = 40;
constexpr int kNope = 128;
constexpr int kRot = 64;
constexpr int kKv = 512;
constexpr int kHeadV = 128;
constexpr int kHeadK = kNope + kRot;  // 192
constexpr int kSlots = ling3::kMlaSplitkMaxSlices;
constexpr int kMMax = 4;

ling3::MlaShape Shape() {
  ling3::MlaShape sh;
  sh.n_embd = 2560;
  sh.n_head = g_heads;
  sh.head_k = kHeadK;
  sh.head_v = kHeadV;
  sh.nope = kNope;
  sh.rot = kRot;
  sh.kv = kKv;
  sh.rope_theta = 6000000.0f;
  return sh;
}

int SliceForTarget(int n_pos, int m, int target_wg) {
  const int target_slices = std::max(1, (target_wg + m - 1) / m);
  return ling3::mla_splitk_slice_auto(n_pos, target_slices);
}

/// max |a - b| over the slots, relative to the largest |value| of either
/// tensor (the tensor-level relative error the per-op compares use).
float RelMax(const std::vector<float>& a, const std::vector<float>& b) {
  float scale = 0.0f;
  float diff = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    scale = std::max(scale, std::max(std::fabs(a[i]), std::fabs(b[i])));
    // A NaN difference must fail the gate, not read as zero.
    diff = std::max(diff, superroc::test::OrInf(std::fabs(a[i] - b[i])));
  }
  return diff / std::max(scale, 1e-30f);
}

/// One mla_attn_splitk_m call. n_pos is the LAST row's position; the cache
/// holds all n_pos rows of the single sequence.
void RunCall(const ling3::MlaShape& sh, const ling3::MlaScalars& sc,
             const ling3::MlaWeights& w, float* cache, int n_pos, int m,
             int slice, int wide, Scratch& s, hipStream_t stream,
             const float* q_abs_pre = nullptr) {
  ling3::MlaCache ch;
  ch.kv = cache;
  ch.s_pos = sh.kv_a();
  ch.s_seq = (std::int64_t)sh.kv_a() * (std::int64_t)n_pos;
  ch.max_pos = n_pos;
  ling3::MlaInputs in;
  in.q = ling3::make_view(s.q, sh.q_dim(), m);
  in.kv_a = ling3::make_view(s.kv_a, sh.kv_a(), m);
  in.gate = ling3::make_view(s.gate, sh.n_head, m);
  in.n_tokens = m;
  in.n_seqs = 1;
  ling3::mla_attn_splitk_m(sh, sc, w, ch, n_pos, in,
                           ling3::make_view(s.out, sh.o_dim(), m), m, s.q_abs,
                           s.part_m, s.part_l, s.part_acc, slice,
                           /*head_shared=*/2, stream, wide,
                           /*q_abs_pre=*/q_abs_pre);
}

int Bits(const ling3::MlaShape& sh, const ling3::MlaScalars& sc,
         const ling3::MlaWeights& w, float* cache) {
  Scratch a;
  Scratch b;
  const std::size_t mrows = (std::size_t)kMMax;
  const std::size_t heads = (std::size_t)sh.n_head;
  const std::size_t kv = (std::size_t)sh.kv;
  // ONE input set for both launches: the gate compares the two kernels on the
  // same q / gate / cache, so the random rows are drawn once and copied into
  // each scratch set (drawing per set would compare different queries).
  std::vector<float> q(mrows * sh.q_dim()), g(mrows * heads);
  for (auto& v : q)
    v = Frnd(-0.5f, 0.5f);
  for (auto& v : g)
    v = Frnd(-2.0f, 2.0f);
  for (Scratch* s : {&a, &b}) {
    s->q = (float*)DevAlloc(mrows * sh.q_dim() * 4);
    s->kv_a = (float*)DevAlloc(mrows * sh.kv_a() * 4);
    s->gate = (float*)DevAlloc(mrows * heads * 4);
    s->q_abs = (float*)DevAlloc(mrows * heads * kv * 4);
    s->part_m = (float*)DevAlloc(mrows * heads * kSlots * 4);
    s->part_l = (float*)DevAlloc(mrows * heads * kSlots * 4);
    s->part_acc = (float*)DevAlloc(mrows * heads * kSlots * kv * 4);
    s->out = (float*)DevAlloc(mrows * sh.o_dim() * 4);
    HIPCK(hipMemcpy(s->q, q.data(), q.size() * 4, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(s->gate, g.data(), g.size() * 4, hipMemcpyHostToDevice));
  }
  // Host staging buffers for the used slots (the largest case: m = 4, 128
  // slices at n_pos 8192 / slice 64).
  std::vector<float> hm, hl, ha;
  std::vector<float> ho((std::size_t)kMMax * sh.o_dim());
  std::vector<float> hm2, hl2, ha2;
  std::vector<float> ho2((std::size_t)kMMax * sh.o_dim());

  for (int n_pos : {2048, 8192, 32768}) {
    for (int m : {1, 2, 4}) {
      for (int slice : {1024, 512, 256, 64}) {
        if (n_pos == 32768 && slice < 192) {
          continue;  // 32K with a 64/128 slice needs more than kSlots slices
        }
        const int k_slices = (n_pos + slice - 1) / slice;
        if (k_slices > kSlots) {
          continue;
        }
        const std::size_t slots = (std::size_t)m * heads * k_slices;
        hm.resize(slots);
        hl.resize(slots);
        ha.resize(slots * kv);
        hm2.resize(slots);
        hl2.resize(slots);
        ha2.resize(slots * kv);
        HIPCK(hipMemset(a.out, 0, (std::size_t)kMMax * sh.o_dim() * 4));
        HIPCK(hipMemset(b.out, 0, (std::size_t)kMMax * sh.o_dim() * 4));
        RunCall(sh, sc, w, cache, n_pos, m, slice, /*wide=*/0, a, nullptr);
        HIPCK(hipDeviceSynchronize());
        RunCall(sh, sc, w, cache, n_pos, m, slice, /*wide=*/1, b, nullptr);
        HIPCK(hipDeviceSynchronize());
        HIPCK(hipMemcpy(hm.data(), a.part_m, slots * 4, hipMemcpyDeviceToHost));
        HIPCK(hipMemcpy(hl.data(), a.part_l, slots * 4, hipMemcpyDeviceToHost));
        HIPCK(hipMemcpy(ha.data(), a.part_acc, slots * kv * 4,
                        hipMemcpyDeviceToHost));
        HIPCK(hipMemcpy(ho.data(), a.out, (std::size_t)kMMax * sh.o_dim() * 4,
                        hipMemcpyDeviceToHost));
        HIPCK(
            hipMemcpy(hm2.data(), b.part_m, slots * 4, hipMemcpyDeviceToHost));
        HIPCK(
            hipMemcpy(hl2.data(), b.part_l, slots * 4, hipMemcpyDeviceToHost));
        HIPCK(hipMemcpy(ha2.data(), b.part_acc, slots * kv * 4,
                        hipMemcpyDeviceToHost));
        HIPCK(hipMemcpy(ho2.data(), b.out, (std::size_t)kMMax * sh.o_dim() * 4,
                        hipMemcpyDeviceToHost));
        const bool pm = std::memcmp(hm.data(), hm2.data(), slots * 4) == 0;
        const bool pl = std::memcmp(hl.data(), hl2.data(), slots * 4) == 0;
        const bool pa = std::memcmp(ha.data(), ha2.data(), slots * kv * 4) == 0;
        const bool po = std::memcmp(ho.data(), ho2.data(),
                                    (std::size_t)kMMax * sh.o_dim() * 4) == 0;
        const bool ok = pm && pl && pa && po;
        std::printf(
            "WIDE_BITS n_pos=%d m=%d slice=%d k_slices=%d threads=%d "
            "part_m=%s part_l=%s part_acc=%s out=%s\n",
            n_pos, m, slice, k_slices, g_heads * 8,
            pm ? "IDENTICAL" : "DIFFERENT", pl ? "IDENTICAL" : "DIFFERENT",
            pa ? "IDENTICAL" : "DIFFERENT", po ? "IDENTICAL" : "DIFFERENT");
        if (ok) {
          continue;
        }
        // The first differing float of the latent partials, for a report.
        std::size_t first = 0;
        for (; first < ha.size(); ++first) {
          if (std::memcmp(&ha[first], &ha2[first], sizeof(float)) != 0) {
            break;
          }
        }
        if (first < ha.size()) {
          std::printf("  first_acc_diff index %zu a %a b %a\n", first,
                      (double)ha[first], (double)ha2[first]);
        }
        if (m >= 2) {
          ++g_fail;
          continue;
        }
        // m = 1 is measured, not gated: the two kernels sum each position in
        // a different order. Only a difference far above the measured ~1e-6
        // fails.
        const float r_acc = RelMax(ha, ha2);
        const float r_l = RelMax(hl, hl2);
        const float r_out = RelMax(ho, ho2);
        std::printf(
            "  M1_MEASURED max_rel part_acc %.3e part_l %.3e out %.3e\n",
            (double)r_acc, (double)r_l, (double)r_out);
        if (r_acc > 1e-4F || r_l > 1e-4F || r_out > 1e-4F) {
          ++g_fail;
        }
      }
    }
  }
  return g_fail == 0 ? 0 : 1;
}

/// Allocate one scratch set and fill the inputs with the test's random rows.
void SetupScratch(const ling3::MlaShape& sh, Scratch& s) {
  const std::size_t mrows = (std::size_t)kMMax;
  const std::size_t heads = (std::size_t)sh.n_head;
  const std::size_t kv = (std::size_t)sh.kv;
  s.q = (float*)DevAlloc(mrows * sh.q_dim() * 4);
  s.kv_a = (float*)DevAlloc(mrows * sh.kv_a() * 4);
  s.gate = (float*)DevAlloc(mrows * heads * 4);
  s.q_abs = (float*)DevAlloc(mrows * heads * kv * 4);
  s.part_m = (float*)DevAlloc(mrows * heads * kSlots * 4);
  s.part_l = (float*)DevAlloc(mrows * heads * kSlots * 4);
  s.part_acc = (float*)DevAlloc(mrows * heads * kSlots * kv * 4);
  s.out = (float*)DevAlloc(mrows * sh.o_dim() * 4);
  std::vector<float> q(mrows * sh.q_dim()), g(mrows * heads);
  for (auto& v : q)
    v = Frnd(-0.5f, 0.5f);
  for (auto& v : g)
    v = Frnd(-2.0f, 2.0f);
  HIPCK(hipMemcpy(s.q, q.data(), q.size() * 4, hipMemcpyHostToDevice));
  HIPCK(hipMemcpy(s.gate, g.data(), g.size() * 4, hipMemcpyHostToDevice));
}

/// Time one launch config (warm-up + `reps` calls) and print it.
void TimeConfig(const ling3::MlaShape& sh, const ling3::MlaScalars& sc,
                const ling3::MlaWeights& w, float* cache, Scratch& s, int n_pos,
                int m, const char* name, int wide, int slice, int reps) {
  const int k_slices = (n_pos + slice - 1) / slice;
  hipEvent_t e0;
  hipEvent_t e1;
  HIPCK(hipEventCreate(&e0));
  HIPCK(hipEventCreate(&e1));
  for (int warm = 0; warm < 5; ++warm) {
    RunCall(sh, sc, w, cache, n_pos, m, slice, wide, s, nullptr,
            /*q_abs_pre=*/s.q_abs);
  }
  HIPCK(hipDeviceSynchronize());
  HIPCK(hipEventRecord(e0, nullptr));
  for (int it = 0; it < reps; ++it) {
    RunCall(sh, sc, w, cache, n_pos, m, slice, wide, s, nullptr,
            /*q_abs_pre=*/s.q_abs);
  }
  HIPCK(hipEventRecord(e1, nullptr));
  HIPCK(hipEventSynchronize(e1));
  float ms = 0.0f;
  HIPCK(hipEventElapsedTime(&ms, e0, e1));
  // m == 1: the hs partial is one workgroup per (8-head group, slice), the
  // wide partial one workgroup per slice holding all heads; m > 1: grouped =
  // k_slices x m x 2 groups of 256 threads, wide = k_slices x m workgroups of
  // n_head * 8 threads. us_per_call covers the partial + reduce (the prep is
  // skipped: q_abs_pre is passed).
  const int grid = m == 1 ? (wide ? k_slices : (sh.n_head / 8) * k_slices)
                          : k_slices * m * (wide ? 1 : 2);
  const int threads = wide ? sh.n_head * 8 : 256;
  std::printf(
      "BENCH n_pos=%d m=%d mode=%s wide=%d slice=%d k_slices=%d "
      "partial_grid=%d partial_threads=%d us_per_call %.2f\n",
      n_pos, m, name, wide, slice, k_slices, grid, threads,
      ms * 1000.0f / (float)reps);
  std::fflush(stdout);
  hipEventDestroy(e0);
  hipEventDestroy(e1);
}

int One(const ling3::MlaShape& sh, const ling3::MlaScalars& sc,
        const ling3::MlaWeights& w, float* cache, int n_pos, int m, int wide,
        int slice, int reps) {
  Scratch s;
  SetupScratch(sh, s);
  // slice <= 0: the wide path's ~120-workgroup target for this (n_pos, m).
  if (slice <= 0) {
    slice = SliceForTarget(n_pos, m, 120);
  }
  TimeConfig(sh, sc, w, cache, s, n_pos, m, "one", wide, slice, reps);
  return 0;
}

int Bench(const ling3::MlaShape& sh, const ling3::MlaScalars& sc,
          const ling3::MlaWeights& w, float* cache, int reps) {
  Scratch s;
  SetupScratch(sh, s);

  struct Config {
    const char* name;
    int wide;
    int slice;
  };
  static const char* const kTargetNames[3] = {"wide120", "wide240", "wide480"};
  for (int n_pos : {2048, 8192, 32768}) {
    for (int m : {1, 2, 4}) {
      Config configs[8];
      int ncfg = 0;
      configs[ncfg++] = {"hs1024", 0, 1024};
      if (n_pos <= 64 * kSlots) {
        configs[ncfg++] = {"hs64", 0, 64};
      }
      configs[ncfg++] = {"wide1024", 1, 1024};
      int target = 120;
      for (int t = 0; t < 3; ++t) {
        configs[ncfg++] = {kTargetNames[t], 1,
                           SliceForTarget(n_pos, m, target)};
        target *= 2;
      }
      for (int c = 0; c < ncfg; ++c) {
        const Config& cf = configs[c];
        const int k_slices = (n_pos + cf.slice - 1) / cf.slice;
        if (k_slices > kSlots) {
          continue;
        }
        TimeConfig(sh, sc, w, cache, s, n_pos, m, cf.name, cf.wide, cf.slice,
                   reps);
      }
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::setbuf(stdout, nullptr);
  const char* mode = argc > 1 ? argv[1] : "bits";
  const int reps = argc > 2 ? std::atoi(argv[2]) : 50;
  const ling3::MlaShape sh = Shape();
  ling3::MlaScalars sc;
  const int q_dim = sh.q_dim();
  const int kv_a = sh.kv_a();
  const int o_dim = sh.o_dim();
  const int max_pos = 32768;

  // Weights: F32 wk_b [n_head][kv][nope], wv_b [n_head][head_v][kv] in the
  // layout the loader binds (the engine passes no transposed copies).
  std::vector<float> wk((std::size_t)sh.n_head * sh.kv * sh.nope);
  std::vector<float> wv((std::size_t)sh.n_head * sh.head_v * sh.kv);
  for (auto& v : wk)
    v = Frnd(-0.05f, 0.05f);
  for (auto& v : wv)
    v = Frnd(-0.05f, 0.05f);
  float* d_wk = (float*)DevAlloc(wk.size() * 4);
  float* d_wv = (float*)DevAlloc(wv.size() * 4);
  HIPCK(hipMemcpy(d_wk, wk.data(), wk.size() * 4, hipMemcpyHostToDevice));
  HIPCK(hipMemcpy(d_wv, wv.data(), wv.size() * 4, hipMemcpyHostToDevice));
  ling3::MlaWeights w;
  w.wk_b = d_wk;
  w.wv_b = d_wv;

  // The cache holds max_pos positions of one sequence.
  std::vector<float> cache((std::size_t)max_pos * kv_a);
  for (auto& v : cache)
    v = Frnd(-0.5f, 0.5f);
  float* d_cache = (float*)DevAlloc(cache.size() * 4);
  HIPCK(hipMemcpy(d_cache, cache.data(), cache.size() * 4,
                  hipMemcpyHostToDevice));

  std::printf(
      "SHAPE n_head=%d head_k=%d head_v=%d kv=%d kv_a=%d q_dim=%d "
      "o_dim=%d\n",
      sh.n_head, sh.head_k, sh.head_v, sh.kv, kv_a, q_dim, o_dim);
  int rc = 0;
  if (std::strcmp(mode, "bits") == 0) {
    rc = Bits(sh, sc, w, d_cache);
  } else if (std::strcmp(mode, "bench") == 0) {
    rc = Bench(sh, sc, w, d_cache, reps);
  } else if (std::strcmp(mode, "one") == 0) {
    // one <n_pos> <m> <wide> <slice> <reps>: a single launch config, for a
    // rocprofv3 trace of just the partial and the reduce.
    if (argc < 7) {
      std::fprintf(stderr, "usage: %s one <n_pos> <m> <wide> <slice> <reps>\n",
                   argv[0]);
      return 64;
    }
    const int n_pos = std::atoi(argv[2]);
    const int m = std::atoi(argv[3]);
    const int wide = std::atoi(argv[4]);
    const int slice = std::atoi(argv[5]);
    rc = One(sh, sc, w, d_cache, n_pos, m, wide, slice, std::atoi(argv[6]));
  } else {
    std::fprintf(stderr, "usage: %s [bits|bench|one ...] [reps]\n", argv[0]);
    return 64;
  }
  std::printf("%s fail=%d\n", g_fail == 0 ? "ALL PASS" : "FAILURES", g_fail);
  return rc == 0 ? 0 : 1;
}
