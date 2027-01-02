#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/core/env.hpp"
#include "src/core/hip/managed_alloc.hpp"
#include <cmath>

#include "src/core/rocm_fp4/superroc_fp4_gemm.hpp"
#include "src/core/rocm_fp4/superroc_fp4_moe_group.hpp"
#include "src/core/rocm_fp4/superroc_fp4_moe_prefill_situ.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/core/rocm_fp4/superroc_fp4_wmma.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"  // MOEX:
#include "src/models/qwen/moe/qwen_moe_prefill.hpp"
#include "src/models/qwen/qwen_fp4_f16_gate.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace {

constexpr int kThreads = 256;
// 1024 * top-8 = 8192 slots, the largest shape superroc_fp4_moe_group_batch
// runs on its parallel kernel (slots <= 8192 and dynamic smem <= 48 KB).
// Default for the SUPERROC_KAT_SUB_TOKENS knob (1024 | 2048 | 4096);
// larger sub-batches run the grouper's serial kernel.
constexpr int kSubTokens = 4096;  // 32k grouper handles slots <= 32768.
constexpr int kGroupCap = 256;
constexpr int kActTileBytes = 576;
constexpr int kMaxUsed = 16;
constexpr int kMaxExpert = 256;

// i in [0, n). Reads g[i], u[i] and writes h[i] only. n is the host-checked
// product slots * n_ff (or n_tokens * n_ff for the dense shared expert).
__global__ void KatSwigluKernel(const float* __restrict__ g,
                                const float* __restrict__ u,
                                float* __restrict__ h, int n) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) {
    h[i] = superroc_fp4_swiglu_elem(g[i], u[i], 0.0F);
  }
}

// i in [0, n_tokens * hidden). y[i] *= sig[i / hidden]. sig has n_tokens
// entries. hidden > 0 is checked on the host.
__global__ void KatScaleRowsKernel(float* __restrict__ y,
                                   const float* __restrict__ sig, int n_tokens,
                                   int hidden) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int n = n_tokens * hidden;
  if (i < n) {
    y[i] *= sig[i / hidden];
  }
}

int KatLaunchSwiglu(const float* g, const float* u, float* h, int n,
                    hipStream_t stream) {
  if (g == nullptr || u == nullptr || h == nullptr || n <= 0) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const int blocks = (n + kThreads - 1) / kThreads;
  KatSwigluKernel<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(g, u,
                                                                          h, n);
  return hipGetLastError() == hipSuccess ? SUPERROC_FP4_OK
                                         : SUPERROC_FP4_ERR_HIP;
}

int KatLaunchScale(float* y, const float* sig, int n_tokens, int hidden,
                   hipStream_t stream) {
  if (y == nullptr || sig == nullptr || n_tokens <= 0 || hidden <= 0) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const long long n = static_cast<long long>(n_tokens) * hidden;
  if (n > 0x7fffffffLL) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const int blocks = (static_cast<int>(n) + kThreads - 1) / kThreads;
  KatScaleRowsKernel<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
      y, sig, n_tokens, hidden);
  return hipGetLastError() == hipSuccess ? SUPERROC_FP4_OK
                                         : SUPERROC_FP4_ERR_HIP;
}

// superroc_fp4_wmma_gemm_dense launches BN=64 blocks, and each block reads four
// 16-token activation tiles. Round the buffer up so that last block stays
// inside the allocation. The epilogue writes only tok < m.
int DenseQ8Tiles(int m) {
  return ((m + 63) / 64) * 4;
}

int GroupQ8Tiles(int slots, int n_expert) {
  return slots / 16 + slots / kGroupCap + n_expert + 2;
}

std::size_t Q8Bytes(int tiles, int k) {
  return static_cast<std::size_t>(std::max(tiles, 1)) *
         static_cast<std::size_t>(std::max(k / 32, 1)) * kActTileBytes;
}

// Routed sub-batch token knob, read once. 1024 | 2048 |
// 4096; anything else (including unset) falls back to kSubTokens with one
// stderr line. Larger sub-batches make slots = sub * n_used exceed the
// parallel grouper's 8192-slot cap; superroc_fp4_moe_group_batch then runs its
// serial kernel (its oracle, no cap), so no grouper change is needed.
int KatSubTokens() {
  static const int sub = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_KAT_SUB_TOKENS");
    if (e != nullptr &&
        (std::strcmp(e, "1024") == 0 || std::strcmp(e, "2048") == 0 ||
         std::strcmp(e, "4096") == 0)) {
      return std::atoi(e);
    }
    std::fprintf(stderr, "KAT sub-tokens rejected '%s', using %d\n",
                 e != nullptr ? e : "(unset)", kSubTokens);
    return kSubTokens;
  }();
  return sub;
}

// The grouper takes 32,768 rows at a time: 4,096 tokens with eight experts
// each, 2,048 with sixteen.
int SubTokensFor(int n_used) {
  return std::min(KatSubTokens(), 32768 / std::max(1, n_used));
}

// When SUPERROC_KAT_MOE_DRAIN=0, skip the Drain at the top of
// LaunchKatMoeRoutedGrouped (the one inside Ensure on reallocation stays).
// Default (unset or anything but "0") keeps the drain.
bool KatMoeDrain() {
  static const bool drain = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_KAT_MOE_DRAIN");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  return drain;
}

// Sync attribution behind KAT_SYNC_PROF=1. drain counts
// Drain() calls (one hipStreamSynchronize each), order counts OrderEvent()
// calls, ensure counts KatBuf (re)allocations (the Ensure realloc path),
// other counts the OnNull hipEventRecord + hipStreamWaitEvent ops. Syncs
// inside superroc_fp4_* callees and KatPrefillProf::Take live outside this file
// and are not counted here; the rocprofv3 runtime-trace reports true totals.
// The one summary line goes to the same stdout as KAT_PREFILL_PROF, printed
// once at process exit (prompt-profile runs are a single chunk).
struct KatSyncProf {
  int chunk = 0;
  long drain = 0, order = 0, ensure = 0, other = 0;
  // The F16 experts: calls, the layers' passes that ran again at shift 4, 6 and
  // 8, those with a token that overflowed there too, and the number of those
  // tokens out of all.
  long f16_calls = 0, f16_again[3] = {}, f16_beyond = 0;
  long long f16_tokens = 0, f16_beyond_tokens = 0;
};

KatSyncProf& KatSync() {
  static KatSyncProf s;
  return s;
}

void KatSyncProfDump() {
  const KatSyncProf& c = KatSync();
  std::printf(
      "KAT_SYNC_PROF chunk=%d drain=%ld order=%ld ensure=%ld other=%ld\n",
      c.chunk, c.drain, c.order, c.ensure, c.other);
  std::printf(
      "KAT_SYNC_PROF f16_calls=%ld again_at_4=%ld again_at_6=%ld "
      "again_at_8=%ld past_8=%ld tokens=%lld tokens_past_8=%lld\n",
      c.f16_calls, c.f16_again[0], c.f16_again[1], c.f16_again[2], c.f16_beyond,
      c.f16_tokens, c.f16_beyond_tokens);
  std::fflush(stdout);
}

bool KatSyncProfOn() {
  static const bool on = [] {
    const char* e = std::getenv("KAT_SYNC_PROF");
    const bool v = e != nullptr && e[0] == '1' && e[1] == '\0';
    if (v)
      std::atexit(KatSyncProfDump);
    return v;
  }();
  return on;
}

struct KatBuf {
  void* p = nullptr;
  std::size_t bytes = 0;

  // True when Need(n) would free this buffer while a previous
  // call's kernels/uploads may still be queued on the stream.
  bool WouldGrow(std::size_t n) const { return p != nullptr && bytes < n; }

  int Need(std::size_t n) {
    if (p != nullptr && bytes >= n) {
      return SUPERROC_FP4_OK;
    }
    if (n > 0 && KatSyncProfOn())
      KatSync().ensure++;
    if (p != nullptr) {
      hipFree(p);
      p = nullptr;
      bytes = 0;
    }
    if (n == 0) {
      return SUPERROC_FP4_OK;
    }
    // The heap of a chip with shared memory is a part of the machine's memory:
    // when it is full, the rest still serves.
    if (superroc::hip::AllocateDeviceOrManaged(&p, n) != hipSuccess) {
      (void)hipGetLastError();  // answered here, not an error of a launch
      p = nullptr;
      bytes = 0;
      return SUPERROC_FP4_ERR_MEMORY;
    }
    bytes = n;
    return SUPERROC_FP4_OK;
  }

  template<typename T>
  T* As() {
    return static_cast<T*>(p);
  }
};

struct KatScratch {
  hipEvent_t order = nullptr;
  KatBuf slot_tok, slot_w, token_slots, slot_dest;
  KatBuf grp_e, grp_off, grp_cnt, grp_zp, grp_zb;
  KatBuf hdr;  // Device header (4 ints) for batch32k; zeroed once per chunk.
  KatBuf gate_e, up_e, hs, down_e;
  KatBuf q8_e, q8_h;

  int OrderEvent() {
    if (KatSyncProfOn())
      KatSync().order++;
    if (order != nullptr) {
      return SUPERROC_FP4_OK;
    }
    if (hipEventCreateWithFlags(&order, hipEventDisableTiming) != hipSuccess) {
      order = nullptr;
      return SUPERROC_FP4_ERR_HIP;
    }
    return SUPERROC_FP4_OK;
  }

  // Sized for one routed sub-batch (SUPERROC_KAT_SUB_TOKENS tokens, default
  // 1024) and for a dense shared expert over the whole chunk
  // (n_tokens <= kKatMoeMaxTokens). Each buffer tracks its own size.
  using Sizes = std::array<std::size_t, 16>;  // the order of Buffers()
  static Sizes SizesFor(int n_tokens, int n_used, int n_expert, int hidden,
                        int n_ff) {
    const int sub = std::min(n_tokens, SubTokensFor(n_used));
    const int slots = sub * n_used;
    const int groups = n_expert + slots / kGroupCap + 2;
    const auto gate =
        static_cast<std::size_t>(std::max(slots, n_tokens)) * n_ff;
    const int tiles =
        std::max(GroupQ8Tiles(slots, n_expert), DenseQ8Tiles(n_tokens));
    const auto ints = [](int n) {
      return static_cast<std::size_t>(n) * sizeof(int);
    };
    static_assert(sizeof(int) == sizeof(float));
    return {ints(slots),
            ints(slots),
            ints(slots),
            ints(slots),
            ints(groups),
            ints(groups),
            ints(groups),
            ints(groups + 1),
            ints(groups + 1),
            ints(SUPERROC_FP4_LS1_HDR_WORDS),
            gate * sizeof(float),
            gate * sizeof(float),
            gate * sizeof(float),
            static_cast<std::size_t>(slots) * hidden * sizeof(float),
            Q8Bytes(tiles, hidden),
            Q8Bytes(tiles, n_ff)};
  }

  std::array<KatBuf*, 16> Buffers() {
    return {&slot_tok, &slot_w, &token_slots, &slot_dest, &grp_e,  &grp_off,
            &grp_cnt,  &grp_zp, &grp_zb,      &hdr,       &gate_e, &up_e,
            &hs,       &down_e, &q8_e,        &q8_h};
  }

  int Ensure(int n_tokens, int n_used, int n_expert, int hidden, int n_ff) {
    int rc = OrderEvent();
    const auto sizes = SizesFor(n_tokens, n_used, n_expert, hidden, n_ff);
    const auto buffers = Buffers();
    for (std::size_t i = 0; rc == SUPERROC_FP4_OK && i < buffers.size(); ++i) {
      rc = buffers[i]->Need(sizes[i]);
    }
    return rc;
  }
};

KatScratch& Scratch() {
  static KatScratch s;
  return s;
}

namespace fn_rocm = superroc::models::qwen38_flash_next::rocm;

// y[t][i] = sum_{s < n_used} weights[t * n_used + s] *
// (float) down_half[(t * n_used + s) * hidden + i], accumulated in float with
// s ascending. The same reduction the grouped path's slot gather sum ends
// with, so the caller's shared-expert add and combine are unchanged.
__global__ void MoeF16CombineKernel(const __half* __restrict__ down_half,
                                    const float* __restrict__ weights,
                                    float* __restrict__ y, int n_tokens,
                                    int n_used, int hidden) {
  const long long i =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long n = static_cast<long long>(n_tokens) * hidden;
  if (i < n) {
    const int t = static_cast<int>(i / hidden);
    const int col = static_cast<int>(i - static_cast<long long>(t) * hidden);
    const float* w = weights + static_cast<std::size_t>(t) * n_used;
    const __half* rows =
        down_half + static_cast<std::size_t>(t) * n_used * hidden + col;
    float acc = 0.0F;
    for (int s = 0; s < n_used; ++s) {
      acc += w[s] * __half2float(rows[static_cast<std::size_t>(s) * hidden]);
    }
    y[i] = acc;
  }
}

namespace fn_rocm = superroc::models::qwen38_flash_next::rocm;

// MOEX: y[t][i] = sum_{s < n_used} weights[t * n_used + s] *
// (float) down_half[(t * n_used + s) * hidden + i], accumulated in float with
// s ascending. The same reduction the grouped path's slot gather sum ends
// with, so the caller's shared-expert add and combine are unchanged.
// With `nonfinite` set, a non-finite sum also stores 1 there: an F16 store
// that overflowed (to infinity) upstream reaches every sum it feeds, so one
// flag covers the gate/up and the down stores. y itself is unchanged.
// `token_flags` then marks the tokens it happened to. With `only` set the sum
// is written for the tokens marked there and every other token keeps its
// bytes: a second pass at a larger shift touches the overflowed tokens alone.
__global__ void MoeF16CombineKernel(const __half* __restrict__ down_half,
                                    const float* __restrict__ weights,
                                    float* __restrict__ y, int n_tokens,
                                    int n_used, int hidden, float down_scale,
                                    int* __restrict__ nonfinite,
                                    int* __restrict__ token_flags,
                                    const int* __restrict__ only) {
  const long long i =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long n = static_cast<long long>(n_tokens) * hidden;
  if (i < n) {
    const int t = static_cast<int>(i / hidden);
    if (only != nullptr && only[t] == 0) {
      return;
    }
    const int col = static_cast<int>(i - static_cast<long long>(t) * hidden);
    const float* w = weights + static_cast<std::size_t>(t) * n_used;
    const __half* rows = down_half +
                         static_cast<std::size_t>(t) * n_used * hidden + col;
    float acc = 0.0F;
    for (int s = 0; s < n_used; ++s) {
      acc += w[s] * (__half2float(rows[static_cast<std::size_t>(s) * hidden]) *
                     down_scale);
    }
    y[i] = acc;
    if (nonfinite != nullptr && !isfinite(acc)) {
      *nonfinite = 1;
      token_flags[t] = 1;
    }
  }
}

// The F32 value is rounded before it is narrowed: without the fence the
// compiler folds both into one instruction that rounds once.
__device__ __forceinline__ __half NarrowRounded(float value) {
  asm volatile("" : "+v"(value));
  return __float2half_rn(value);
}

constexpr int kTailThreads = 256;
constexpr int kTailDim = 2048;

// QwenMoeRowTail: one token's row per block. The routed sum is formed as in
// MoeF16CombineKernel, or read from `y`. The square sums are added in the order
// of BatchedRMSNormKernel: over the thread's columns, then halving the 256
// threads, here after one barrier (every wave repeats the last steps for
// itself). A row with a sum that is not finite is not written, only marked.
template<bool FromY>
__global__ void MoeRowTailKernel(
    const __half* __restrict__ down_half, const float* __restrict__ weights,
    const float* __restrict__ y, const float* __restrict__ shared,
    float* __restrict__ hidden, const float* __restrict__ next_norm,
    __half* __restrict__ next_half, int n_used, float down_scale, float eps,
    int* __restrict__ nonfinite, int* __restrict__ token_flags,
    const int* __restrict__ only) {
  constexpr int kItems = kTailDim / kTailThreads;
  const std::size_t t = blockIdx.x;
  if (only != nullptr && only[t] == 0) {
    return;
  }
  const int tid = threadIdx.x;
  const std::size_t base = t * kTailDim;
  const float* w = weights + t * n_used;
  const __half* rows = down_half + base * n_used;
  float value[kItems];
  float sum_sq = 0.0F;
  bool bad = false;
#pragma unroll
  for (int j = 0; j < kItems; ++j) {
    const int col = tid + j * kTailThreads;
    float acc = 0.0F;
    if constexpr (FromY) {
      acc = y[base + col];
    } else {
      for (int s = 0; s < n_used; ++s) {
        acc = __fmaf_rn(
            w[s], __half2float(rows[s * kTailDim + col]) * down_scale, acc);
      }
      bad = bad || !isfinite(acc);
    }
    if (shared != nullptr) {
      acc = __fadd_rn(acc, shared[base + col]);
    }
    const float v = __fadd_rn(hidden[base + col], acc);
    value[j] = v;
    sum_sq = __fmaf_rn(v, v, sum_sq);
  }
  __shared__ float sums[kTailThreads];
  __shared__ unsigned marks[kTailThreads / 32];
  sums[tid] = sum_sq;
  const int lane = tid & 31;
  if constexpr (!FromY) {
    const unsigned mask = __ballot(bad);
    if (lane == 0) {
      marks[tid / 32] = mask;
    }
  }
  __syncthreads();
  if constexpr (!FromY) {
    if (nonfinite != nullptr) {
      unsigned any = 0;
#pragma unroll
      for (int i = 0; i < kTailThreads / 32; ++i) {
        any |= marks[i];
      }
      if (any != 0) {
        if (tid == 0) {
          *nonfinite = 1;
          token_flags[t] = 1;
        }
        return;
      }
    }
  }
  float inv_rms = 0.0F;
  if (next_norm != nullptr) {
    const float* p = sums + lane;
    float total = ((p[0] + p[128]) + (p[64] + p[192])) +
                  ((p[32] + p[160]) + (p[96] + p[224]));
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
      total += __shfl_down(total, offset);
    }
    total = __shfl(total, 0);
    inv_rms = rsqrtf((total / static_cast<float>(kTailDim)) + eps);
  }
#pragma unroll
  for (int j = 0; j < kItems; ++j) {
    const int col = tid + j * kTailThreads;
    hidden[base + col] = value[j];
    if (next_norm != nullptr) {
      next_half[base + col] =
          NarrowRounded(__fmul_rn(value[j] * inv_rms, next_norm[col]));
    }
  }
}

// MOEX: page-locked host buffer for the copied counts and the block map, so
// the asynchronous uploads read memory that never moves and is never
// reallocated under a pending copy (the Flash-Next executor pins its tile
// map the same way). Grown like the device buffers.
struct F16HostBuf {
  void* p = nullptr;
  std::size_t bytes = 0;

  // True when Need(n) would release this pinned buffer while a
  // previous call's async upload may still read it.
  bool WouldGrow(std::size_t n) const { return p != nullptr && bytes < n; }

  int Need(std::size_t n) {
    if (p != nullptr && bytes >= n) {
      return SUPERROC_FP4_OK;
    }
    if (p != nullptr) {
      hipHostFree(p);
      p = nullptr;
      bytes = 0;
    }
    if (n == 0) {
      return SUPERROC_FP4_OK;
    }
    if (hipHostMalloc(&p, n) != hipSuccess) {
      (void)hipGetLastError();
      p = nullptr;
      bytes = 0;
      return SUPERROC_FP4_ERR_MEMORY;
    }
    bytes = n;
    return SUPERROC_FP4_OK;
  }

  template <typename T>
  T* As() {
    return static_cast<T*>(p);
  }
};

// MOEX: the F16 routed-expert route's own scratch. Device buffers grow on
// demand and the host side keeps the copied expert counts and the block map,
// both pinned; nothing here is shared with the grouped path's KatScratch.
struct F16MoeScratch {
  KatBuf counts, bounds, cursors, rows_token, rows_slot, blocks;
  KatBuf x_half, up_half, down_half;
  F16HostBuf counts_host, blocks_host;
  // Overflow guard: one device int the combine sets on a non-finite sum, its
  // pinned host copy, and whether the device int has been zeroed yet.
  KatBuf nonfinite;
  F16HostBuf nonfinite_host;
  bool nonfinite_zeroed = false;
  // One int per token: `flags` marks the tokens whose sum was not finite and
  // stays zero between calls, `retry` those the next pass writes.
  KatBuf flags, retry;
  std::size_t flags_zeroed = 0;  // bytes of `flags` cleared so far

  using Sizes = std::array<std::size_t, 12>;  // the order of Buffers()
  static Sizes SizesFor(int n_tokens, int n_used, int n_expert, int hidden,
                        int n_ff) {
    const std::size_t slots = static_cast<std::size_t>(n_tokens) * n_used;
    const std::size_t experts = static_cast<std::size_t>(n_expert);
    const std::size_t rows =
        fn_rocm::RoutedCompactRows(slots, experts) * sizeof(std::int32_t);
    // Same upper bound the Flash-Next block map is sized with
    // (32 * ((slots + experts * 15) / 16 + experts + 1) entries).
    const std::size_t cap = 32 * ((slots + experts * 15) / 16 + experts + 1);
    return {experts * sizeof(std::uint32_t),
            (experts + 1) * sizeof(std::int32_t),
            experts * sizeof(std::int32_t),
            rows,
            rows,
            cap * sizeof(std::int32_t),
            static_cast<std::size_t>(n_tokens) * hidden * sizeof(__half),
            slots * static_cast<std::size_t>(n_ff) * sizeof(__half),
            slots * static_cast<std::size_t>(hidden) * sizeof(__half),
            sizeof(int),
            static_cast<std::size_t>(n_tokens) * sizeof(int),
            static_cast<std::size_t>(n_tokens) * sizeof(int)};
  }

  std::array<KatBuf*, 12> Buffers() {
    return {&counts, &bounds,  &cursors,   &rows_token, &rows_slot, &blocks,
            &x_half, &up_half, &down_half, &nonfinite,  &flags,     &retry};
  }

  int Ensure(int n_tokens, int n_used, int n_expert, int hidden, int n_ff,
             hipStream_t stream) {
    const Sizes sizes = SizesFor(n_tokens, n_used, n_expert, hidden, n_ff);
    const auto buffers = Buffers();
    const std::size_t need_counts = sizes[0];
    const std::size_t need_blocks = sizes[5];
    // Drain the previous call's queued kernels/uploads before any
    // free+reallocate below. Steady state (no growth) skips the sync.
    bool grows = counts_host.WouldGrow(need_counts) ||
                 blocks_host.WouldGrow(need_blocks);
    for (std::size_t i = 0; i < buffers.size(); ++i) {
      grows = grows || buffers[i]->WouldGrow(sizes[i]);
    }
    if (grows && hipStreamSynchronize(stream) != hipSuccess) {
      return SUPERROC_FP4_ERR_HIP;
    }
    int rc = SUPERROC_FP4_OK;
    for (std::size_t i = 0; rc == SUPERROC_FP4_OK && i < buffers.size(); ++i) {
      rc = buffers[i]->Need(sizes[i]);
    }
    const auto need_host = [&](F16HostBuf& b, std::size_t n) {
      return rc == SUPERROC_FP4_OK ? (rc = b.Need(n)) : rc;
    };
    need_host(counts_host, need_counts);
    need_host(blocks_host, need_blocks);
    need_host(nonfinite_host, sizeof(int));
    return rc;
  }
};

F16MoeScratch& F16Scratch() {
  static F16MoeScratch s;
  return s;
}

// MOEX: the block map build is the Flash-Next executor's append_blocks logic
// verbatim: full 64/128-row tiles and the short remainder tiles are merged so
// both kinds run side by side across the layer, and each block entry is
// expert | row tile << 10 | tile << 16.
std::uint32_t AppendF16Blocks(const std::uint32_t* counts, int n_expert,
                              std::uint32_t tile_rows,
                              std::uint32_t row_tiles,
                              std::int32_t* tiles, std::uint32_t n_tiles) {
  const std::uint32_t experts = static_cast<std::uint32_t>(n_expert);
  const std::uint32_t begin = n_tiles;
  std::uint32_t full = 0;
  std::uint32_t light = 0;
  for (std::uint32_t e = 0; e < experts; ++e) {
    const std::uint32_t r = counts[e];
    full += r / tile_rows;
    light += r % tile_rows != 0 ? 1U : 0U;
  }
  const std::uint32_t total = full + light;
  std::uint32_t e_full = 0;
  std::uint32_t j_full = 0;
  std::uint32_t e_light = 0;
  std::uint32_t done_full = 0;
  std::uint32_t done_light = 0;
  const auto next_full = [&] {
    while (e_full < experts && j_full >= counts[e_full] / tile_rows) {
      ++e_full;
      j_full = 0;
    }
    return e_full | ((j_full++) << 16);
  };
  const auto next_light = [&] {
    while (e_light < experts && counts[e_light] % tile_rows == 0) {
      ++e_light;
    }
    const std::uint32_t tile =
        e_light | ((counts[e_light] / tile_rows) << 16);
    ++e_light;
    return tile;
  };
  for (std::uint32_t t = 0; t < total; ++t) {
    // Keep the two kinds in proportion over the whole layer.
    const bool take_full =
        done_light == light ||
        (done_full < full &&
         static_cast<std::uint64_t>(done_full) * light <=
             static_cast<std::uint64_t>(done_light) * full);
    const std::uint32_t tile = take_full ? next_full() : next_light();
    done_full += take_full ? 1U : 0U;
    done_light += take_full ? 0U : 1U;
    for (std::uint32_t r = 0; r < row_tiles; ++r) {
      tiles[n_tiles++] = static_cast<std::int32_t>(
          (tile & 0x3FFU) | (r << 10) | (tile & 0xFFFF0000U));
    }
  }
  return n_tiles - begin;
}

int Drain(hipStream_t stream) {
  if (KatSyncProfOn())
    KatSync().drain++;
  if (hipStreamSynchronize(stream) != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  return SUPERROC_FP4_OK;
}

template<typename F>
int OnNull(hipStream_t stream, F&& body) {
  int rc = Drain(stream);
  if (rc != SUPERROC_FP4_OK)
    return rc;
  rc = body();
  if (rc != SUPERROC_FP4_OK)
    return rc;
  hipEvent_t order = Scratch().order;
  if (hipEventRecord(order, nullptr) != hipSuccess)
    return SUPERROC_FP4_ERR_HIP;
  if (KatSyncProfOn())
    KatSync().other++;
  if (hipStreamWaitEvent(stream, order, 0) != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  if (KatSyncProfOn())
    KatSync().other++;
  return SUPERROC_FP4_OK;
}

int CheckShape(int qtype, int n_tokens, int hidden, int n_ff) {
  if (qtype != SUPERROC_FP4_Q4_0_ROCMFP4 &&
      qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST) {
    return SUPERROC_FP4_ERR_TYPE;
  }
  if (n_tokens <= 0 || n_tokens > kKatMoeMaxTokens || hidden <= 0 ||
      n_ff <= 0) {
    return SUPERROC_FP4_ERR_ARG;
  }
  if ((hidden % 32) != 0 || (n_ff % 32) != 0) {
    return SUPERROC_FP4_ERR_ARG;
  }
  if (superroc_fp4_row_bytes(qtype, hidden) == 0 ||
      superroc_fp4_row_bytes(qtype, n_ff) == 0) {
    return SUPERROC_FP4_ERR_TYPE;
  }
  return SUPERROC_FP4_OK;
}

// 64-token grouped GEMM gate, read once. SUPERROC_FP4_GRP64 zero
// keeps the 16-token path; unset or anything else takes the 64-token
// path when the shape gate (average >= 32 tokens per group) passes.
bool Grp64Enabled() {
  static const bool on = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_FP4_GRP64");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  return on;
}

int RoutedSub(int qtype, const void* gate, const void* up, const void* down,
              const float* x, const int* ids, const float* weights, int m,
              int n_used, int n_expert, int hidden, int n_ff, float* y,
              hipStream_t stream) {
  KatScratch& s = Scratch();
  const int slots = m * n_used;
  const int grp_capacity = n_expert + slots / kGroupCap + 2;
  if (s.slot_tok.bytes < static_cast<std::size_t>(slots) * sizeof(int) ||
      s.grp_e.bytes < static_cast<std::size_t>(grp_capacity) * sizeof(int)) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const std::size_t stride_k =
      static_cast<std::size_t>(n_ff) * superroc_fp4_row_bytes(qtype, hidden);
  const std::size_t stride_ff =
      static_cast<std::size_t>(hidden) * superroc_fp4_row_bytes(qtype, n_ff);
  // The header lives on the device now (s.hdr, 4 ints, zeroed once per
  // chunk by the caller). No D2H here: n_groups/total_tiles come out of
  // hdr_dev inside the GEMM kernels, which launch over the host-known bound
  // max_tiles = GroupQ8Tiles(slots, n_expert) (>= the true tile count, the
  // same bound Ensure sized the q8 scratch with).
  int* hdr_dev = s.hdr.As<int>();
  const int max_tiles = GroupQ8Tiles(slots, n_expert);
  int* slot_tok = s.slot_tok.As<int>();
  float* slot_w = s.slot_w.As<float>();
  int* token_slots = s.token_slots.As<int>();
  int* slot_dest = s.slot_dest.As<int>();
  int* grp_e = s.grp_e.As<int>();
  int* grp_off = s.grp_off.As<int>();
  int* grp_cnt = s.grp_cnt.As<int>();
  int* grp_zp = s.grp_zp.As<int>();
  int* grp_zb = s.grp_zb.As<int>();
  float* gate_e = s.gate_e.As<float>();
  float* up_e = s.up_e.As<float>();
  float* hs = s.hs.As<float>();
  float* down_e = s.down_e.As<float>();
  // Host-side audits from host-known bounds only (the true header stays on
  // the device; STATUS is checked once per chunk by the caller). grp arrays
  // hold grp_capacity groups by construction; the q8 scratch holds max_tiles
  // by Ensure.
  if (Q8Bytes(max_tiles, hidden) > s.q8_e.bytes ||
      Q8Bytes(max_tiles, n_ff) > s.q8_h.bytes) {
    std::fprintf(stderr, "KAT grouped tiles rejected slots=%d tokens=%d\n",
                 slots, m);
    return SUPERROC_FP4_ERR_ARG;
  }
  int rc = OnNull(stream, [&] {
    return superroc_fp4_moe_group_batch32k(
        ids, weights, nullptr, m, n_used, n_used, n_expert, kGroupCap, slot_tok,
        slot_w, token_slots, grp_e, grp_off, grp_cnt, grp_zp, slot_dest,
        grp_capacity, slots, hdr_dev);
  });
  if (rc != SUPERROC_FP4_OK)
    return rc;
  const int hs_n = slots * n_ff;
  if (s.gate_e.bytes < static_cast<std::size_t>(hs_n) * sizeof(float) ||
      s.down_e.bytes <
          static_cast<std::size_t>(slots) * hidden * sizeof(float)) {
    return SUPERROC_FP4_ERR_ARG;
  }
  // 64-token blocks when the average group holds >= 32 tokens:
  // the true tiles/groups need the header D2H, so the
  // gate runs on the host-known bounds (both GEMM paths are
  // bit-identical; this only moves the crossover). max_tiles >=
  // 2 * grp_capacity first holds at slots >= 4404 for 256 experts.
  const bool use64 = Grp64Enabled() && max_tiles >= 2 * grp_capacity;
  if (use64) {
    rc = OnNull(stream, [&] {
      return superroc_fp4_moe_group_blocks_dev(grp_cnt, hdr_dev, 64, grp_zb,
                                               stream);
    });
    if (rc != SUPERROC_FP4_OK)
      return rc;
  }
  rc = OnNull(stream, [&] {
    if (superroc_fp4_wmma_quant(x, slot_tok, slot_dest, s.q8_e.p, slots,
                                hidden) != SUPERROC_FP4_OK) {
      return SUPERROC_FP4_ERR_HIP;
    }
    // KAT grouped prefill asks for BK=4 on this call. Ling's gemm_grp
    // still reads SUPERROC_FP4_MOE_V2 and stays at BK=2 when that env is unset.
    if (use64) {
      if (superroc_fp4_wmma_gemm_grp64_dev(
              qtype, gate, stride_k, grp_e, grp_off, grp_cnt, grp_zp, hdr_dev,
              max_tiles, s.q8_e.p, gate_e, nullptr, hidden, n_ff,
              grp_zb) != SUPERROC_FP4_OK) {
        return SUPERROC_FP4_ERR_HIP;
      }
    } else if (superroc_fp4_wmma_gemm_grp_bk_dev(
                   qtype, gate, stride_k, grp_e, grp_off, grp_cnt, grp_zp,
                   hdr_dev, max_tiles, s.q8_e.p, gate_e, nullptr, hidden, n_ff,
                   /*bk=*/4) != SUPERROC_FP4_OK) {
      return SUPERROC_FP4_ERR_HIP;
    }
    if (use64) {
      if (superroc_fp4_wmma_gemm_grp64_dev(qtype, up, stride_k, grp_e, grp_off,
                                           grp_cnt, grp_zp, hdr_dev, max_tiles,
                                           s.q8_e.p, up_e, nullptr, hidden,
                                           n_ff, grp_zb) != SUPERROC_FP4_OK) {
        return SUPERROC_FP4_ERR_HIP;
      }
    } else if (superroc_fp4_wmma_gemm_grp_bk_dev(
                   qtype, up, stride_k, grp_e, grp_off, grp_cnt, grp_zp,
                   hdr_dev, max_tiles, s.q8_e.p, up_e, nullptr, hidden, n_ff,
                   /*bk=*/4) != SUPERROC_FP4_OK) {
      return SUPERROC_FP4_ERR_HIP;
    }
    return SUPERROC_FP4_OK;
  });
  if (rc != SUPERROC_FP4_OK)
    return rc;
  rc = KatLaunchSwiglu(gate_e, up_e, hs, hs_n, stream);
  if (rc != SUPERROC_FP4_OK)
    return rc;
  rc = OnNull(stream, [&] {
    if (superroc_fp4_wmma_quant(hs, nullptr, slot_dest, s.q8_h.p, slots,
                                n_ff) != SUPERROC_FP4_OK) {
      return SUPERROC_FP4_ERR_HIP;
    }
    if (use64) {
      if (superroc_fp4_wmma_gemm_grp64_dev(
              qtype, down, stride_ff, grp_e, grp_off, grp_cnt, grp_zp, hdr_dev,
              max_tiles, s.q8_h.p, down_e, slot_w, n_ff, hidden,
              grp_zb) != SUPERROC_FP4_OK) {
        return SUPERROC_FP4_ERR_HIP;
      }
    } else if (superroc_fp4_wmma_gemm_grp_bk_dev(
                   qtype, down, stride_ff, grp_e, grp_off, grp_cnt, grp_zp,
                   hdr_dev, max_tiles, s.q8_h.p, down_e, slot_w, n_ff, hidden,
                   /*bk=*/4) != SUPERROC_FP4_OK) {
      return SUPERROC_FP4_ERR_HIP;
    }
    if (superroc_fp4_slot_gather_sum(down_e, token_slots, y, n_used, hidden,
                                     m) != SUPERROC_FP4_OK) {
      return SUPERROC_FP4_ERR_HIP;
    }
    return SUPERROC_FP4_OK;
  });
  return rc;
}

}  // namespace

std::size_t KatMoeGroupedScratchBytes(int n_tokens, int n_used, int n_expert,
                                      int hidden, int n_ff, int shared_ff) {
  // The shared expert takes the same buffers for the whole pass.
  const auto routed =
      KatScratch::SizesFor(n_tokens, n_used, n_expert, hidden, n_ff);
  const auto shared = KatScratch::SizesFor(n_tokens, 1, 1, hidden, shared_ff);
  std::size_t bytes = 0;
  for (std::size_t i = 0; i < routed.size(); ++i) {
    bytes += std::max(routed[i], shared[i]);
  }
  return bytes;
}

std::size_t KatMoeGroupedScratchHeldBytes() {
  std::size_t bytes = 0;
  for (const KatBuf* buffer : Scratch().Buffers()) {
    bytes += buffer->bytes;
  }
  return bytes;
}

bool ReserveKatMoeGroupedScratch(int n_tokens, int n_used, int n_expert,
                                 int hidden, int n_ff) {
  if (Scratch().Ensure(n_tokens, n_used, n_expert, hidden, n_ff) ==
      SUPERROC_FP4_OK) {
    return true;
  }
  (void)hipGetLastError();
  return false;
}

std::size_t QwenMoeRoutedF16ScratchBytes(int n_tokens, int n_used, int n_expert,
                                         int hidden, int n_ff) {
  std::size_t bytes = 0;
  for (const std::size_t size :
       F16MoeScratch::SizesFor(n_tokens, n_used, n_expert, hidden, n_ff)) {
    bytes += size;
  }
  return bytes;
}

std::size_t QwenMoeRoutedF16ScratchHeldBytes() {
  std::size_t bytes = 0;
  for (const KatBuf* buffer : F16Scratch().Buffers()) {
    bytes += buffer->bytes;
  }
  return bytes;
}

bool ReserveQwenMoeRoutedF16Scratch(int n_tokens, int n_used, int n_expert,
                                    int hidden, int n_ff) {
  F16MoeScratch& s = F16Scratch();
  const std::size_t held = QwenMoeRoutedF16ScratchHeldBytes();
  if (s.Ensure(n_tokens, n_used, n_expert, hidden, n_ff, nullptr) ==
      SUPERROC_FP4_OK) {
    return true;
  }
  // The refusal is this function's answer, not an error of the next launch.
  (void)hipGetLastError();
  // Buffers another engine of this process still uses are not ours to free.
  if (held == 0) {
    for (KatBuf* buffer : s.Buffers()) {
      if (buffer->p != nullptr) {
        (void)hipFree(buffer->p);
        *buffer = {};
      }
    }
  }
  return false;
}

int LaunchKatMoeRoutedGrouped(int qtype, const void* gate, const void* up,
                              const void* down, const float* x, const int* ids,
                              const float* weights, int n_tokens, int n_used,
                              int n_expert, int hidden, int n_ff, float* y,
                              hipStream_t stream) {
  if (gate == nullptr || up == nullptr || down == nullptr || x == nullptr ||
      ids == nullptr || weights == nullptr || y == nullptr) {
    return SUPERROC_FP4_ERR_ARG;
  }
  int rc = CheckShape(qtype, n_tokens, hidden, n_ff);
  if (rc != SUPERROC_FP4_OK)
    return rc;
  if (n_used <= 0 || n_used > kMaxUsed || n_expert <= 0 ||
      n_expert > kMaxExpert) {
    return SUPERROC_FP4_ERR_ARG;
  }
  if (static_cast<long long>(n_tokens) * n_used * n_ff > 0x7fffffffLL) {
    return SUPERROC_FP4_ERR_ARG;
  }
  if (KatSyncProfOn())
    KatSync().chunk = n_tokens;
  if (KatMoeDrain()) {
    rc = Drain(stream);
    if (rc != SUPERROC_FP4_OK)
      return rc;
  }
  rc = Scratch().Ensure(n_tokens, n_used, n_expert, hidden, n_ff);
  if (rc != SUPERROC_FP4_OK)
    return rc;
  // One zeroing of the device header per chunk; batch32k only ever
  // sets STATUS (sticky ERR), so a single D2H after the sub-batch loop sees
  // every sub-batch's status. Synchronous (16 bytes), hence ordered before
  // the default-stream grouper kernels.
  if (hipMemset(Scratch().hdr.As<int>(), 0,
                SUPERROC_FP4_LS1_HDR_WORDS * sizeof(int)) != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  const int sub_tok = SubTokensFor(n_used);
  for (int t0 = 0; t0 < n_tokens; t0 += sub_tok) {
    const int m = std::min(sub_tok, n_tokens - t0);
    const std::size_t tok = static_cast<std::size_t>(t0);
    rc = RoutedSub(qtype, gate, up, down, x + tok * hidden,
                   ids + tok * static_cast<std::size_t>(n_used),
                   weights + tok * static_cast<std::size_t>(n_used), m, n_used,
                   n_expert, hidden, n_ff, y + tok * hidden, stream);
    if (rc != SUPERROC_FP4_OK)
      return rc;
  }
  // The single host read of the chunk's header. A non-OK status fails
  // the chunk with the existing message.
  int hdr_host[SUPERROC_FP4_LS1_HDR_WORDS] = {0, 0, 0, 0};
  if (hipMemcpy(hdr_host, Scratch().hdr.As<int>(),
                SUPERROC_FP4_LS1_HDR_WORDS * sizeof(int),
                hipMemcpyDeviceToHost) != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  if (hdr_host[SUPERROC_FP4_LS1_HDR_STATUS] != SUPERROC_FP4_OK) {
    std::fprintf(stderr, "KAT grouped routing rejected status=%d tokens=%d\n",
                 hdr_host[SUPERROC_FP4_LS1_HDR_STATUS], n_tokens);
    return SUPERROC_FP4_ERR_ARG;
  }
  return SUPERROC_FP4_OK;
}

int LaunchKatMoeSharedDense(int qtype, const void* gate, const void* up,
                            const void* down, const float* x, const float* sig,
                            int n_tokens, int hidden, int n_ff, float* y,
                            hipStream_t stream) {
  if (gate == nullptr || up == nullptr || down == nullptr || x == nullptr ||
      sig == nullptr || y == nullptr) {
    return SUPERROC_FP4_ERR_ARG;
  }
  int rc = CheckShape(qtype, n_tokens, hidden, n_ff);
  if (rc != SUPERROC_FP4_OK)
    return rc;
  if (static_cast<long long>(n_tokens) * n_ff > 0x7fffffffLL) {
    return SUPERROC_FP4_ERR_ARG;
  }
  rc = Drain(stream);
  if (rc != SUPERROC_FP4_OK)
    return rc;
  // n_used/n_expert only size the routed half of the scratch. The dense
  // path needs the q8 pad and the [n_tokens, n_ff] SwiGLU rows.
  rc = Scratch().Ensure(n_tokens, /*n_used=*/1, /*n_expert=*/1, hidden, n_ff);
  if (rc != SUPERROC_FP4_OK)
    return rc;
  KatScratch& s = Scratch();
  const int hs_n = n_tokens * n_ff;
  if (s.gate_e.bytes < static_cast<std::size_t>(hs_n) * sizeof(float)) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const int dense_tiles = DenseQ8Tiles(n_tokens);
  if (Q8Bytes(dense_tiles, hidden) > s.q8_e.bytes ||
      Q8Bytes(dense_tiles, n_ff) > s.q8_h.bytes) {
    return SUPERROC_FP4_ERR_ARG;
  }
  float* gate_e = s.gate_e.As<float>();
  float* up_e = s.up_e.As<float>();
  float* hs = s.hs.As<float>();
  rc = OnNull(stream, [&] {
    if (superroc_fp4_wmma_quant(x, nullptr, nullptr, s.q8_e.p, n_tokens,
                                hidden) != SUPERROC_FP4_OK) {
      return SUPERROC_FP4_ERR_HIP;
    }
    if (superroc_fp4_wmma_gemm_dense(qtype, gate, s.q8_e.p, gate_e, hidden,
                                     n_ff, n_tokens) != SUPERROC_FP4_OK) {
      return SUPERROC_FP4_ERR_HIP;
    }
    if (superroc_fp4_wmma_gemm_dense(qtype, up, s.q8_e.p, up_e, hidden, n_ff,
                                     n_tokens) != SUPERROC_FP4_OK) {
      return SUPERROC_FP4_ERR_HIP;
    }
    return SUPERROC_FP4_OK;
  });
  if (rc != SUPERROC_FP4_OK)
    return rc;
  rc = KatLaunchSwiglu(gate_e, up_e, hs, hs_n, stream);
  if (rc != SUPERROC_FP4_OK)
    return rc;
  rc = OnNull(stream, [&] {
    if (superroc_fp4_wmma_quant(hs, nullptr, nullptr, s.q8_h.p, n_tokens,
                                n_ff) != SUPERROC_FP4_OK) {
      return SUPERROC_FP4_ERR_HIP;
    }
    if (superroc_fp4_wmma_gemm_dense(qtype, down, s.q8_h.p, y, n_ff, hidden,
                                     n_tokens) != SUPERROC_FP4_OK) {
      return SUPERROC_FP4_ERR_HIP;
    }
    return SUPERROC_FP4_OK;
  });
  if (rc != SUPERROC_FP4_OK)
    return rc;
  return KatLaunchScale(y, sig, n_tokens, hidden, stream);
}

bool MoeF16ExpertsOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_MOE_F16_EXPERTS");
    return e != nullptr && std::strcmp(e, "1") == 0;
  }();
  return on;
}

int MoeF16MinRows() {
  static const int rows = [] {
    const char* e = std::getenv("SUPERROC_MOE_F16_ROWS");
    const long v = e != nullptr ? std::strtol(e, nullptr, 10) : 2;
    return v >= 2 && v <= 128 ? static_cast<int>(v) : 2;
  }();
  return rows;
}

// Power-of-two shift on the F16 intermediates (opt-in
// SUPERROC_MOE_F16_SHIFT; read once, default 0; 0/4/6/8 allowed, else 0).
int MoeF16Shift() {
  static const int shift = [] {
    const char* e = std::getenv("SUPERROC_MOE_F16_SHIFT");
    if (e == nullptr) return 0;
    if (std::strcmp(e, "4") == 0) return 4;
    if (std::strcmp(e, "6") == 0) return 6;
    if (std::strcmp(e, "8") == 0) return 8;
    return 0;
  }();
  return shift;
}

// The next shift with kernels above `shift`, or -1 past the last one.
int MoeF16NextShift(int shift) {
  if (shift < 4) return 4;
  if (shift < 6) return 6;
  if (shift < 8) return 8;
  return -1;
}

// Overflow guard (read once, on unless SUPERROC_MOE_F16_GUARD=0). An F16
// store above 65504 becomes infinity and the layer's output turns
// non-finite. With the guard, a call whose combined output is not finite is
// run again with the next larger shift, and past shift 8 it returns "not
// taken" so the caller runs the grouped path. A call that stays finite keeps
// its output bit for bit; the cost is one wait on the stream per call.
bool MoeF16GuardOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_MOE_F16_GUARD");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  return on;
}

// Diagnosis only. Behind SUPERROC_MOE_F16_CHECK=1 (read once): scan one
// buffer for max |v| over finite values and the count of non-finite values.
bool MoeF16CheckOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_MOE_F16_CHECK");
    return e != nullptr && std::strcmp(e, "1") == 0;
  }();
  return on;
}

__global__ void F16CheckStats(const void* p, bool half, long long n,
                              float* out2) {
  const long long tid =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long stride =
      static_cast<long long>(blockDim.x) * gridDim.x;
  for (long long idx = tid; idx < n; idx += stride) {
    float v = 0.0F;
    if (half) {
      v = __half2float(static_cast<const __half*>(p)[idx]);
    } else {
      v = static_cast<const float*>(p)[idx];
    }
    const float a = fabsf(v);
    if (!isfinite(a)) {
      atomicAdd(&out2[1], 1.0F);
    } else {
      int bits = 0;
      __builtin_memcpy(&bits, &a, sizeof(bits));
      atomicMax(reinterpret_cast<int*>(out2), bits);
    }
  }
}

float* F16CheckDevOut() {
  static float* p = nullptr;
  if (p == nullptr) {
    if (hipMalloc(&p, 2 * sizeof(float)) != hipSuccess) return nullptr;
  }
  return p;
}

// One stats pass over (p, half, n) on stream; writes finite max and the
// non-finite count. Returns false on HIP failure (caller keeps its rc).
bool F16CheckOne(const void* p, bool half, long long n, hipStream_t stream,
                 float* max_out, long long* nf_out) {
  float* d = F16CheckDevOut();
  if (d == nullptr || p == nullptr || n <= 0) return false;
  if (hipMemsetAsync(d, 0, 2 * sizeof(float), stream) != hipSuccess) {
    return false;
  }
  long long blocks = (n + 255) / 256;
  if (blocks < 1) blocks = 1;
  if (blocks > 4096) blocks = 4096;
  F16CheckStats<<<(unsigned)blocks, kThreads, 0, stream>>>(p, half, n, d);
  if (hipGetLastError() != hipSuccess) return false;
  if (hipStreamSynchronize(stream) != hipSuccess) return false;
  float h[2] = {0.0F, 0.0F};
  if (hipMemcpy(h, d, 2 * sizeof(float), hipMemcpyDeviceToHost) !=
      hipSuccess) {
    return false;
  }
  *max_out = h[0];
  *nf_out = static_cast<long long>(h[1] + 0.5F);
  return true;
}

namespace {

__global__ void WidenHalfRowKernel(const __half* __restrict__ src,
                                   float* __restrict__ dst, int hidden) {
  for (int i = static_cast<int>(threadIdx.x); i < hidden;
       i += static_cast<int>(blockDim.x)) {
    dst[i] = __half2float(src[i]);
  }
}

// Tokens whose products fit F16 at no shift take the grouped experts, a few at
// a time and apart from the rest of their pass. That route computes each row by
// itself. So neither what such a token gets nor the route of the others depends
// on where the prompt was cut. `marks` holds one int per token. The F16
// products are done here, and their buffers take the gathered rows.
int GroupedForMarkedTokens(F16MoeScratch& s, const int* marks, int qtype,
                           const void* gate, const void* up, const void* down,
                           const float* x, const int* ids, const float* weights,
                           int n_tokens, int n_used, int n_expert, int hidden,
                           int n_ff, float* y, hipStream_t stream, bool gelu,
                           const __half* x_half, MoeMarkedRows marked_rows) {
  constexpr std::size_t kAtOnce = 64;
  const std::size_t row = static_cast<std::size_t>(hidden);
  const std::size_t used = static_cast<std::size_t>(n_used);
  const std::size_t few = std::min<std::size_t>(
      {kAtOnce, s.down_half.bytes / (row * sizeof(float)),
       s.x_half.bytes / (row * sizeof(float)),
       s.up_half.bytes / (used * (sizeof(int) + sizeof(float)))});
  if (few == 0) return SUPERROC_FP4_ERR_ARG;
  float* few_x = s.down_half.As<float>();
  float* few_y = s.x_half.As<float>();
  int* few_ids = s.up_half.As<int>();
  float* few_weights = s.up_half.As<float>() + few * used;

  std::vector<int> marked(static_cast<std::size_t>(n_tokens));
  if (hipStreamSynchronize(stream) != hipSuccess ||
      hipMemcpy(marked.data(), marks, marked.size() * sizeof(int),
                hipMemcpyDeviceToHost) != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  std::vector<std::size_t> tokens;
  for (std::size_t t = 0; t < marked.size(); ++t) {
    if (marked[t] != 0) tokens.push_back(t);
  }
  if (KatSyncProfOn()) {
    ++KatSync().f16_beyond;
    KatSync().f16_beyond_tokens += static_cast<long long>(tokens.size());
  }
  const auto copy = [&](void* to, const void* from, std::size_t bytes) {
    return hipMemcpyAsync(to, from, bytes, hipMemcpyDeviceToDevice, stream) ==
           hipSuccess;
  };
  for (std::size_t at = 0; at < tokens.size(); at += few) {
    const std::size_t m = std::min(few, tokens.size() - at);
    bool ok = true;
    for (std::size_t i = 0; i < m && ok; ++i) {
      const std::size_t t = tokens[at + i];
      if (x != nullptr) {
        ok = copy(few_x + i * row, x + t * row, row * sizeof(float));
      } else if (x_half != nullptr) {
        WidenHalfRowKernel<<<1, kThreads, 0, stream>>>(x_half + t * row,
                                                       few_x + i * row, hidden);
        ok = hipGetLastError() == hipSuccess;
      } else {
        ok = false;
      }
      ok = ok && copy(few_ids + i * used, ids + t * used, used * sizeof(int)) &&
           copy(few_weights + i * used, weights + t * used,
                used * sizeof(float));
    }
    if (!ok || hipStreamSynchronize(stream) != hipSuccess) {
      return SUPERROC_FP4_ERR_HIP;
    }
    const int rows = static_cast<int>(m);
    const int rc =
        gelu
            ? (marked_rows != nullptr
                   ? marked_rows(qtype, gate, down, few_x, few_ids, few_weights,
                                 rows, n_used, n_expert, hidden, n_ff, few_y,
                                 stream)
                   : superroc_fp4_moe_prefill_gelu(qtype, gate, down, few_x,
                                                   few_ids, few_weights, rows,
                                                   n_used, n_expert, hidden,
                                                   n_ff, few_y, stream))
            : LaunchKatMoeRoutedGrouped(qtype, gate, up, down, few_x, few_ids,
                                        few_weights, rows, n_used, n_expert,
                                        hidden, n_ff, few_y, stream);
    if (rc != SUPERROC_FP4_OK) return rc;
    // That route also launches on the default stream.
    if (hipStreamSynchronize(nullptr) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
      return SUPERROC_FP4_ERR_HIP;
    }
    for (std::size_t i = 0; i < m && ok; ++i) {
      ok = copy(y + tokens[at + i] * row, few_y + i * row, row * sizeof(float));
    }
    if (!ok || hipStreamSynchronize(stream) != hipSuccess) {
      return SUPERROC_FP4_ERR_HIP;
    }
  }
  return SUPERROC_FP4_OK;
}

// `gelu`: the experts of LaunchGeluMoeRoutedF16, `up` points at the up rows of
// expert 0 inside the tensor `gate`. They take every row count, so that a row
// has the same bits in a pass of any length.
int RoutedF16(int qtype, const void* gate, const void* up, const void* down,
              const float* x, const int* ids, const float* weights,
              int n_tokens, int n_used, int n_expert, int hidden, int n_ff,
              float* y, hipStream_t stream, bool gelu, QwenMoeRowTail* tail,
              const __half* x_half_in = nullptr,
              MoeMarkedRows marked_rows = nullptr) {
  if (tail != nullptr) {
    tail->partial = false;
    if (!QwenMoeRowTailFits(static_cast<std::size_t>(hidden)) ||
        tail->shared == nullptr || tail->hidden == nullptr ||
        (tail->next_norm != nullptr && tail->next_half == nullptr)) {
      return SUPERROC_FP4_ERR_ARG;
    }
  }
  const bool ready_half =
      (tail != nullptr && tail->x_half != nullptr) || x_half_in != nullptr;
  // Not taken: the caller keeps today's grouped path. The 5.25-bit type
  // (file type 141) is taken with the GELU experts only, and only with a
  // route for the rows that overflow: the grouped path has no 141.
  const bool fp5 = (qtype == SUPERROC_FP4_Q5_0_ROCMFP5);
  if ((qtype != SUPERROC_FP4_Q4_0_ROCMFP4 &&
       qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST &&
       !(fp5 && gelu)) ||
      (n_tokens < MoeF16MinRows() && !gelu) ||
      (gelu && hidden % 256 != 0) ||
      (fp5 && gelu && marked_rows == nullptr) ||
      !superroc::models::qwen::QwenMoeShapeFitsF16(hidden, n_ff, n_expert,
                                                   n_used)) {
    return 1;
  }
  if (n_expert <= 0 || gate == nullptr || up == nullptr || down == nullptr ||
      (x == nullptr && !ready_half) || ids == nullptr || weights == nullptr ||
      (y == nullptr && tail == nullptr)) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const long long slots_ll = static_cast<long long>(n_tokens) * n_used;
  if (static_cast<long long>(n_tokens) * hidden > 0x7fffffffLL ||
      slots_ll * n_ff > 0x7fffffffLL || slots_ll * hidden > 0x7fffffffLL) {
    return SUPERROC_FP4_ERR_ARG;
  }
  F16MoeScratch& s = F16Scratch();
  int rc = s.Ensure(n_tokens, n_used, n_expert, hidden, n_ff, stream);
  if (rc != SUPERROC_FP4_OK) return rc;
  std::uint32_t* counts = s.counts.As<std::uint32_t>();
  std::int32_t* bounds = s.bounds.As<std::int32_t>();
  std::int32_t* cursors = s.cursors.As<std::int32_t>();
  std::int32_t* rows_token = s.rows_token.As<std::int32_t>();
  std::int32_t* rows_slot = s.rows_slot.As<std::int32_t>();
  std::int32_t* blocks = s.blocks.As<std::int32_t>();
  const __half* x_half =
      (tail != nullptr && tail->x_half != nullptr)
          ? static_cast<const __half*>(tail->x_half)
          : (x_half_in != nullptr ? x_half_in : s.x_half.As<__half>());
  __half* up_half = s.up_half.As<__half>();
  __half* down_half = s.down_half.As<__half>();

  // Expert counts, copied back so the host can size the block map. Both host
  // buffers are pinned, as the Flash-Next executor pins its tile map, so the
  // asynchronous copies read page-locked memory; the sync below still orders
  // the download before the map is built.
  std::uint32_t* counts_host = s.counts_host.As<std::uint32_t>();
  std::int32_t* blocks_host = s.blocks_host.As<std::int32_t>();
  fn_rocm::ExpertCounts(ids, counts, static_cast<std::uint32_t>(n_tokens),
                        static_cast<std::uint32_t>(n_expert),
                        static_cast<std::uint32_t>(n_used), stream);
  if (hipMemcpyAsync(counts_host, counts,
                     static_cast<std::size_t>(n_expert) *
                         sizeof(std::uint32_t),
                     hipMemcpyDeviceToHost, stream) != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  if (hipStreamSynchronize(stream) != hipSuccess) return SUPERROC_FP4_ERR_HIP;

  // Block map: down blocks first (64-row tiles, 128 rows per block), then the
  // gate/up pair blocks (128-row tiles, 64 rows per block).
  const std::uint32_t row_tiles_down =
      static_cast<std::uint32_t>((hidden + 127) / 128);
  const std::uint32_t row_tiles_pair =
      static_cast<std::uint32_t>((n_ff + 63) / 64);
  std::uint64_t need_blocks = 0;
  for (int e = 0; e < n_expert; ++e) {
    need_blocks +=
        (counts_host[static_cast<std::size_t>(e)] + 63u) / 64u;
  }
  need_blocks *= row_tiles_down;
  std::uint64_t pair_need = 0;
  for (int e = 0; e < n_expert; ++e) {
    pair_need +=
        (counts_host[static_cast<std::size_t>(e)] + 127u) / 128u;
  }
  need_blocks += pair_need * row_tiles_pair;
  if (need_blocks * sizeof(std::int32_t) > s.blocks_host.bytes) {
    return SUPERROC_FP4_ERR_ARG;
  }

  std::uint32_t n_tiles = 0;
  const std::uint32_t down_blocks =
      AppendF16Blocks(counts_host, n_expert, 64, row_tiles_down, blocks_host,
                      n_tiles);
  n_tiles += down_blocks;
  const std::uint32_t pair_offset = n_tiles;
  const std::uint32_t pair_blocks =
      AppendF16Blocks(counts_host, n_expert, 128, row_tiles_pair, blocks_host,
                      n_tiles);
  n_tiles += pair_blocks;
  if (n_tiles != 0 &&
      hipMemcpyAsync(blocks, blocks_host,
                     static_cast<std::size_t>(n_tiles) * sizeof(std::int32_t),
                     hipMemcpyHostToDevice, stream) != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }

  // Per-call counter for the check line below.
  const bool check = tail == nullptr && MoeF16CheckOn();
  static int f16check_call = 0;
  const int my_call = check ? ++f16check_call : 0;

  // Compact the (token, slot) pairs by expert, then narrow the token rows to
  // F16 once for both routed projections.
  fn_rocm::RoutedCompact(ids, counts, bounds, cursors, rows_token, rows_slot,
                         static_cast<std::uint32_t>(n_tokens),
                         static_cast<std::uint32_t>(n_used),
                         static_cast<std::uint32_t>(n_expert), stream);
  if (!ready_half) {
    fn_rocm::NarrowActivations(x, s.x_half.As<__half>(), false,
                               static_cast<std::size_t>(n_tokens) * hidden,
                               stream);
  }
  float x_max = -1.0F;
  long long x_nf = -1;
  float xh_max = -1.0F;
  long long xh_nf = -1;
  if (check) {
    const long long nx = static_cast<long long>(n_tokens) * hidden;
    if (x == nullptr || !F16CheckOne(x, false, nx, stream, &x_max, &x_nf)) {
      x_max = -1.0F;
      x_nf = -1;
    }
    if (!F16CheckOne(x_half, true, nx, stream, &xh_max, &xh_nf)) {
      xh_max = -1.0F;
      xh_nf = -1;
    }
  }

  // Exact power-of-two shift before the F16 store, undone in the
  // combine (opt-in SUPERROC_MOE_F16_SHIFT; 0 keeps today's launch exactly).
  // Both FP4 flavours share the F16 kernels; only the block scale layout
  // differs, which the kernel template selects on the weight type.
  const fn_rocm::WeightType wt =
      qtype == SUPERROC_FP4_Q4_0_ROCMFP4
          ? fn_rocm::WeightType::kQ4_0_ROCMFP4
          : (qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST
                 ? fn_rocm::WeightType::kQ4_0_ROCMFP4_FAST
                 : fn_rocm::WeightType::kQ5_0_ROCMFP5);
  const bool guard = MoeF16GuardOn();
  int* nonfinite = guard ? s.nonfinite.As<int>() : nullptr;
  int* nonfinite_host = s.nonfinite_host.As<int>();
  if (guard && !s.nonfinite_zeroed) {
    if (hipMemsetAsync(nonfinite, 0, sizeof(int), stream) != hipSuccess) {
      return SUPERROC_FP4_ERR_HIP;
    }
    s.nonfinite_zeroed = true;
  }
  int* flags = guard ? s.flags.As<int>() : nullptr;
  int* retry = s.retry.As<int>();
  // Clean after every call; only a buffer that grew holds anything else.
  if (guard && s.flags_zeroed != s.flags.bytes) {
    if (hipMemsetAsync(flags, 0, s.flags.bytes, stream) != hipSuccess) {
      return SUPERROC_FP4_ERR_HIP;
    }
    s.flags_zeroed = s.flags.bytes;
  }
  if (KatSyncProfOn()) {
    ++KatSync().f16_calls;
    KatSync().f16_tokens += n_tokens;
  }
  const int* only = nullptr;
  const long long n = static_cast<long long>(n_tokens) * hidden;
  const int grid = static_cast<int>((n + kThreads - 1) / kThreads);
  for (int pair_shift = MoeF16Shift();;) {
    const float down_scale =
        pair_shift == 0 ? 1.0F : static_cast<float>(1 << pair_shift);
    if (!fn_rocm::RoutedMappedGatedF16Gemm(
            gate, up, wt, x_half,
            blocks + pair_offset, pair_blocks, bounds, rows_token, rows_slot,
            up_half, static_cast<std::size_t>(n_ff),
            static_cast<std::size_t>(hidden), stream, 1, pair_shift, 128,
            gelu ? fn_rocm::RoutedF16Epilogue::Gelu
                 : fn_rocm::RoutedF16Epilogue::SwiGLU,
            gelu ? static_cast<std::size_t>(n_ff) * 2 : 0)) {
      return SUPERROC_FP4_ERR_ARG;
    }
    float up_max = -1.0F;
    long long up_nf = -1;
    if (check) {
      const long long nup =
          static_cast<long long>(n_tokens) * n_used * n_ff;
      if (!F16CheckOne(up_half, true, nup, stream, &up_max, &up_nf)) {
        up_max = -1.0F;
        up_nf = -1;
      }
    }
    if (!fn_rocm::RoutedMappedF16Gemm(
            down, wt, up_half, blocks,
            down_blocks, bounds, rows_slot, rows_slot, down_half,
            static_cast<std::size_t>(hidden), static_cast<std::size_t>(n_ff),
            stream)) {
      return SUPERROC_FP4_ERR_ARG;
    }
    float down_max = -1.0F;
    long long down_nf = -1;
    if (check) {
      const long long ndown =
          static_cast<long long>(n_tokens) * n_used * hidden;
      if (!F16CheckOne(down_half, true, ndown, stream, &down_max, &down_nf)) {
        down_max = -1.0F;
        down_nf = -1;
      }
    }

    if (tail != nullptr) {
      MoeRowTailKernel<false><<<static_cast<unsigned>(n_tokens), kTailThreads,
                                0, stream>>>(
          down_half, weights, nullptr, tail->shared, tail->hidden,
          tail->next_norm, static_cast<__half*>(tail->next_half), n_used,
          down_scale, tail->eps, nonfinite, flags, only);
    } else {
      MoeF16CombineKernel<<<static_cast<unsigned>(grid), kThreads, 0,
                            stream>>>(down_half, weights, y, n_tokens, n_used,
                                      hidden, down_scale, nonfinite, flags,
                                      only);
    }
    if (hipGetLastError() != hipSuccess) return SUPERROC_FP4_ERR_HIP;
    float y_max = -1.0F;
    long long y_nf = -1;
    if (check) {
      if (!F16CheckOne(y, false, n, stream, &y_max, &y_nf)) {
        y_max = -1.0F;
        y_nf = -1;
      }
      std::fprintf(stderr,
                   "f16check call=%d x=%.6g/%lld xh=%.6g/%lld up=%.6g/%lld "
                   "down=%.6g/%lld y=%.6g/%lld shift=%d\n",
                   my_call, x_max, x_nf, xh_max, xh_nf, up_max, up_nf,
                   down_max, down_nf, y_max, y_nf, pair_shift);
      std::fflush(stderr);
    }
    if (!guard) break;
    if (hipMemcpyAsync(nonfinite_host, nonfinite, sizeof(int),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
      return SUPERROC_FP4_ERR_HIP;
    }
    if (*nonfinite_host == 0) break;
    // Overflowed: note the tokens and clear the flags (ordered before the
    // next combine), then run the products again one shift up and write those
    // tokens alone. What fits at no shift goes to the grouped path, again those
    // tokens alone. The other tokens do not depend on who shares their pass.
    const std::size_t token_bytes =
        static_cast<std::size_t>(n_tokens) * sizeof(int);
    if (hipMemcpyAsync(retry, flags, token_bytes, hipMemcpyDeviceToDevice,
                       stream) != hipSuccess ||
        hipMemsetAsync(flags, 0, token_bytes, stream) != hipSuccess ||
        hipMemsetAsync(nonfinite, 0, sizeof(int), stream) != hipSuccess) {
      return SUPERROC_FP4_ERR_HIP;
    }
    only = retry;
    const int next = MoeF16NextShift(pair_shift);
    static bool told = false;
    if (!told) {
      told = true;
      std::fprintf(stderr,
                   "[moe-f16] routed experts overflowed F16 at shift %d; "
                   "such tokens run again at a larger shift%s\n",
                   pair_shift,
                   next < 0 ? " (past shift 8: on the grouped path)" : "");
      std::fflush(stderr);
    }
    if (next < 0) {
      if (tail != nullptr) {
        tail->partial = true;
        return 1;
      }
      return GroupedForMarkedTokens(s, retry, qtype, gate, up, down, x, ids,
                                    weights, n_tokens, n_used, n_expert, hidden,
                                    n_ff, y, stream, gelu, x_half, marked_rows);
    }
    pair_shift = next;
    if (KatSyncProfOn()) ++KatSync().f16_again[(next - 4) / 2];
  }
  return SUPERROC_FP4_OK;
}

}  // namespace

int LaunchQwenMoeRoutedF16(int qtype, const void* gate, const void* up,
                           const void* down, const float* x, const int* ids,
                           const float* weights, int n_tokens, int n_used,
                           int n_expert, int hidden, int n_ff, float* y,
                           hipStream_t stream, QwenMoeRowTail* tail) {
  return RoutedF16(qtype, gate, up, down, x, ids, weights, n_tokens, n_used,
                   n_expert, hidden, n_ff, y, stream, /*gelu=*/false, tail);
}

int LaunchGeluMoeRoutedF16(int qtype, const void* gate_up, const void* down,
                           const float* x, const int* ids, const float* weights,
                           int n_tokens, int n_used, int n_expert, int hidden,
                           int n_ff, float* y, hipStream_t stream,
                           const __half* x_half, MoeMarkedRows marked_rows) {
  if (gate_up == nullptr || hidden <= 0 || n_ff <= 0) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const auto* up =
      static_cast<const std::uint8_t*>(gate_up) +
      static_cast<std::size_t>(n_ff) * superroc_fp4_row_bytes(qtype, hidden);
  return RoutedF16(qtype, gate_up, up, down, x, ids, weights, n_tokens, n_used,
                   n_expert, hidden, n_ff, y, stream, /*gelu=*/true, nullptr,
                   x_half, marked_rows);
}

bool QwenMoeRowTailFits(std::size_t hidden) { return hidden == kTailDim; }

int LaunchQwenMoeRowTail(const float* y, const QwenMoeRowTail& tail,
                         int n_tokens, int hidden, hipStream_t stream) {
  if (!QwenMoeRowTailFits(static_cast<std::size_t>(hidden)) || n_tokens < 1 ||
      y == nullptr || tail.hidden == nullptr ||
      (tail.next_norm != nullptr && tail.next_half == nullptr)) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const int* only = tail.partial ? F16Scratch().retry.As<int>() : nullptr;
  MoeRowTailKernel<true><<<static_cast<unsigned>(n_tokens), kTailThreads, 0,
                           stream>>>(
      nullptr, nullptr, y, tail.shared, tail.hidden, tail.next_norm,
      static_cast<__half*>(tail.next_half), 0, 1.0F, tail.eps, nullptr,
      nullptr, only);
  return hipGetLastError() == hipSuccess ? SUPERROC_FP4_OK
                                         : SUPERROC_FP4_ERR_HIP;
}
