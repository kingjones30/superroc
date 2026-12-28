#include "src/core/rocm_fp4/superroc_fp4_moe_prefill_situ.hpp"

#include "src/core/rocm_fp4/superroc_fp4_gemm.hpp"
#include "src/core/rocm_fp4/superroc_fp4_moe_group.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/core/rocm_fp4/superroc_fp4_wmma.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static SuperrocFp4ExpertProf g_ink_expert_prof{};

namespace {

constexpr int kThreads = 256;
constexpr int kGroupCap = 256;
constexpr int kActTileBytes = 576;
constexpr int kMaxTokens = kFp4MoePrefillMaxTokens;
constexpr int kMaxUsed = 8;
constexpr int kMaxExpert = 256;

// Elementwise merged-output SITU: i in [0, slots * n_ff). Slot t = i / n_ff,
// row j = i % n_ff; g = gu[t * 2*n_ff + j], u = gu[t * 2*n_ff + n_ff + j].
// Same formula as superroc_fp4_situ_elem (expf/tanhf, float): this TU cannot
// call that TU-local device function, so the three ops are spelled out here.
__global__ void SituMergedKernel(const float* __restrict__ gu,
                                 float* __restrict__ h, int n_ff, float beta,
                                 float lb, int n) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) {
    const int t = i / n_ff;
    const int j = i - t * n_ff;
    const std::size_t row = static_cast<std::size_t>(t) * (2 * static_cast<std::size_t>(n_ff));
    const float g = gu[row + static_cast<std::size_t>(j)];
    const float u = gu[row + static_cast<std::size_t>(n_ff) + static_cast<std::size_t>(j)];
    const float s = 1.0f / (1.0f + expf(-g));
    const float a = beta * tanhf(g / beta);
    const float v = (lb > 0.0f) ? lb * tanhf(u / lb) : u;
    h[i] = a * s * v;
  }
}

int SituLaunchMerged(const float* gu, float* h, int slots, int n_ff,
                      float beta, float lb, hipStream_t stream) {
  if (gu == nullptr || h == nullptr || slots <= 0 || n_ff <= 0) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const long long n = static_cast<long long>(slots) * n_ff;
  if (n > 0x7fffffffLL) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const int blocks = (static_cast<int>(n) + kThreads - 1) / kThreads;
  SituMergedKernel<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
      gu, h, n_ff, beta, lb, static_cast<int>(n));
  return hipGetLastError() == hipSuccess ? SUPERROC_FP4_OK : SUPERROC_FP4_ERR_HIP;
}

// Elementwise merged-output GELU-tanh (gemma4): the SITU kernel's indexing,
// h = 0.5*g*(1 + tanh(c*g*(1 + a*g*g))) * u in f32, the same formula and
// order as superroc_fp4_gelu_tanh_elem in superroc_fp4_gemv_q8.hip.
__global__ void GeluMergedKernel(const float* __restrict__ gu,
                                 float* __restrict__ h, int n_ff, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) {
    const int t = i / n_ff;
    const int j = i - t * n_ff;
    const std::size_t row =
        static_cast<std::size_t>(t) * (2 * static_cast<std::size_t>(n_ff));
    const float g = gu[row + static_cast<std::size_t>(j)];
    const float u =
        gu[row + static_cast<std::size_t>(n_ff) + static_cast<std::size_t>(j)];
    const float c = 0.79788456080286535587989211986876f;
    const float a = 0.044715f;
    const float th = tanhf(c * g * (1.0f + a * g * g));
    h[i] = 0.5f * g * (1.0f + th) * u;
  }
}

int GeluLaunchMerged(const float* gu, float* h, int slots, int n_ff,
                     hipStream_t stream) {
  if (gu == nullptr || h == nullptr || slots <= 0 || n_ff <= 0) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const long long n = static_cast<long long>(slots) * n_ff;
  if (n > 0x7fffffffLL) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const int blocks = (static_cast<int>(n) + kThreads - 1) / kThreads;
  GeluMergedKernel<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
      gu, h, n_ff, static_cast<int>(n));
  return hipGetLastError() == hipSuccess ? SUPERROC_FP4_OK : SUPERROC_FP4_ERR_HIP;
}

// Activation of RoutedCall: the SITU entries pass kActSitu, the gemma4 entry
// kActGelu. Host-side only: it picks which elementwise kernel runs.
constexpr int kActSitu = 0;
constexpr int kActGelu = 1;

// superroc_fp4_wmma_gemm_dense launches BN=64 blocks, and each block reads four
// 16-token activation tiles. Round the buffer up so that last block stays
// inside the allocation. (Kept for symmetry with the KAT TU; the routed path
// below uses GroupQ8Tiles.)
int GroupQ8Tiles(int slots, int n_expert) {
  return slots / 16 + slots / kGroupCap + n_expert + 2;
}

std::size_t Q8Bytes(int tiles, int k) {
  return static_cast<std::size_t>(std::max(tiles, 1)) *
         static_cast<std::size_t>(std::max(k / 32, 1)) * kActTileBytes;
}

struct SituBuf {
  void* p = nullptr;
  std::size_t bytes = 0;

  int Need(std::size_t n) {
    if (p != nullptr && bytes >= n) {
      return SUPERROC_FP4_OK;
    }
    if (p != nullptr) {
      (void)hipFree(p);
      p = nullptr;
      bytes = 0;
    }
    if (n == 0) {
      return SUPERROC_FP4_OK;
    }
    if (hipMalloc(&p, n) != hipSuccess) {
      p = nullptr;
      bytes = 0;
      return SUPERROC_FP4_ERR_HIP;
    }
    bytes = n;
    return SUPERROC_FP4_OK;
  }

  template <typename T>
  T* As() {
    return static_cast<T*>(p);
  }
};

struct SituScratch {
  hipEvent_t order = nullptr;
  SituBuf slot_tok, slot_w, token_slots, slot_dest;
  SituBuf grp_e, grp_off, grp_cnt, grp_zp, grp_zb;
  SituBuf hdr;  // Device header (4 ints) for batch32k; zeroed once per call.
  // Compact lists for the 16/64 split. Same capacity as the grouper arrays.
  SituBuf sm_e, sm_off, sm_cnt, sm_zp, sm_zb, sm_hdr;
  SituBuf lg_e, lg_off, lg_cnt, lg_zp, lg_zb, lg_hdr;
  SituBuf cmp_gu, cmp_down, cmp_bad;
  SituBuf gu_e, hs, down_e;
  SituBuf q8_e, q8_h;

  int OrderEvent() {
    if (order != nullptr) {
      return SUPERROC_FP4_OK;
    }
    if (hipEventCreateWithFlags(&order, hipEventDisableTiming) != hipSuccess) {
      order = nullptr;
      return SUPERROC_FP4_ERR_HIP;
    }
    return SUPERROC_FP4_OK;
  }

  // Sized for one call over n_tokens <= kMaxTokens at top-kMaxUsed
  // (slots <= 32768, the 32k grouper's cap). Each buffer tracks its own size.
  int Ensure(int n_tokens, int n_used, int n_expert, int k, int n_ff) {
    const int slots = n_tokens * n_used;
    const int groups = n_expert + slots / kGroupCap + 2;
    const int gu_n = slots * 2 * n_ff;
    const int down_n = slots * k;
    const int tiles = GroupQ8Tiles(slots, n_expert);
    int rc = OrderEvent();
    if (rc != SUPERROC_FP4_OK) return rc;
    const auto need = [&](SituBuf& b, std::size_t n) {
      return rc == SUPERROC_FP4_OK ? (rc = b.Need(n)) : rc;
    };
    need(slot_tok, static_cast<std::size_t>(slots) * sizeof(int));
    need(slot_w, static_cast<std::size_t>(slots) * sizeof(float));
    need(token_slots, static_cast<std::size_t>(slots) * sizeof(int));
    need(slot_dest, static_cast<std::size_t>(slots) * sizeof(int));
    need(grp_e, static_cast<std::size_t>(groups) * sizeof(int));
    need(grp_off, static_cast<std::size_t>(groups) * sizeof(int));
    need(grp_cnt, static_cast<std::size_t>(groups) * sizeof(int));
    need(grp_zp, static_cast<std::size_t>(groups + 1) * sizeof(int));
    need(grp_zb, static_cast<std::size_t>(groups + 1) * sizeof(int));
    need(hdr, static_cast<std::size_t>(SUPERROC_FP4_LS1_HDR_WORDS) * sizeof(int));
    need(sm_e, static_cast<std::size_t>(groups) * sizeof(int));
    need(sm_off, static_cast<std::size_t>(groups) * sizeof(int));
    need(sm_cnt, static_cast<std::size_t>(groups) * sizeof(int));
    need(sm_zp, static_cast<std::size_t>(groups + 1) * sizeof(int));
    need(sm_zb, static_cast<std::size_t>(groups + 1) * sizeof(int));
    need(sm_hdr, static_cast<std::size_t>(SUPERROC_FP4_LS1_HDR_WORDS) * sizeof(int));
    need(lg_e, static_cast<std::size_t>(groups) * sizeof(int));
    need(lg_off, static_cast<std::size_t>(groups) * sizeof(int));
    need(lg_cnt, static_cast<std::size_t>(groups) * sizeof(int));
    need(lg_zp, static_cast<std::size_t>(groups + 1) * sizeof(int));
    need(lg_zb, static_cast<std::size_t>(groups + 1) * sizeof(int));
    need(lg_hdr, static_cast<std::size_t>(SUPERROC_FP4_LS1_HDR_WORDS) * sizeof(int));
    need(gu_e, static_cast<std::size_t>(gu_n) * sizeof(float));
    need(hs, static_cast<std::size_t>(slots * n_ff) * sizeof(float));
    need(down_e, static_cast<std::size_t>(down_n) * sizeof(float));
    need(q8_e, Q8Bytes(tiles, k));
    need(q8_h, Q8Bytes(tiles, n_ff));
    return rc;
  }
};

SituScratch& Scratch() {
  static SituScratch s;
  return s;
}

int Drain(hipStream_t stream) {
  if (hipStreamSynchronize(stream) != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  return SUPERROC_FP4_OK;
}

template <typename F>
int OnNull(hipStream_t stream, F&& body) {
  // A caller on the null stream is in order with the body already.
  if (stream == nullptr) return body();
  int rc = Drain(stream);
  if (rc != SUPERROC_FP4_OK) return rc;
  rc = body();
  if (rc != SUPERROC_FP4_OK) return rc;
  hipEvent_t order = Scratch().order;
  if (hipEventRecord(order, nullptr) != hipSuccess) return SUPERROC_FP4_ERR_HIP;
  if (hipStreamWaitEvent(stream, order, 0) != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  return SUPERROC_FP4_OK;
}

int CheckShape(int qtype, int n_tokens, int n_used, int n_expert, int k,
               int n_ff) {
  if (qtype != SUPERROC_FP4_Q4_0_ROCMFP4 && qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST &&
      qtype != SUPERROC_FP4_Q8_0) {
    return SUPERROC_FP4_ERR_ARG;
  }
  if (n_tokens <= 0 || n_tokens > kMaxTokens || n_used <= 0 ||
      n_used > kMaxUsed || n_expert <= 0 || n_expert > kMaxExpert) {
    return SUPERROC_FP4_ERR_ARG;
  }
  if (k <= 0 || n_ff <= 0) {
    return SUPERROC_FP4_ERR_ARG;
  }
  if ((k % 32) != 0 || (n_ff % 32) != 0) {
    return SUPERROC_FP4_ERR_ARG;
  }
  if (superroc_fp4_row_bytes(qtype, k) == 0 ||
      superroc_fp4_row_bytes(qtype, n_ff) == 0) {
    return SUPERROC_FP4_ERR_ARG;
  }
  // Ensure() and the kernels index slots * 2 * n_ff and slots * k in int.
  const long long slots = static_cast<long long>(n_tokens) * n_used;
  if (slots * 2 * n_ff > 0x7fffffffLL || slots * k > 0x7fffffffLL) {
    return SUPERROC_FP4_ERR_ARG;
  }
  return SUPERROC_FP4_OK;
}

// 64-token grouped GEMM gate, read once. SUPERROC_FP4_GRP64 zero
// keeps the 16-token path; unset or anything else takes the 64-token
// path when the shape gate (average >= 32 tokens per group) passes.
// Same rule as the KAT TU so both grouped paths stay comparable.
bool Grp64Enabled() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_FP4_GRP64");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  return on;
}

// Unset = 16: groups with cnt <= 16 on the 16-token kernel, the rest on
// the 64-token kernel. That cut was the fastest bit-identical one on
// FAST and A4H8X at n=512 and n=2048. 0 keeps today's single launch.
// 32 and 48 are the other measured cuts. Anything else is an error.
// Read every call so a test can setenv between passes.
int MoeSplitT() {
  const char* e = std::getenv("SUPERROC_FP4_MOE_SPLIT");
  if (e == nullptr || e[0] == '\0') {
    return 16;
  }
  if (std::strcmp(e, "0") == 0) {
    return 0;
  }
  if (std::strcmp(e, "16") == 0) {
    return 16;
  }
  if (std::strcmp(e, "32") == 0) {
    return 32;
  }
  if (std::strcmp(e, "48") == 0) {
    return 48;
  }
  std::fprintf(stderr,
               "SITU prefill: SUPERROC_FP4_MOE_SPLIT='%s' is not 0, 16, 32, or 48\n",
               e);
  return -1;
}

bool ExpertProfileOn() {
  const char* e = std::getenv("SUPERROC_INK_EXPERT_PROFILE");
  return e != nullptr && std::strcmp(e, "1") == 0;
}

bool ExpertCmpOn() {
  const char* e = std::getenv("SUPERROC_INK_EXPERT_CMP");
  return e != nullptr && std::strcmp(e, "1") == 0;
}

enum ExpertEventSlot {
  kXeGroup0 = 0,
  kXeGroup1,
  kXeQuantX0,
  kXeQuantX1,
  kXeGateUp0,
  kXeGateUp1,
  kXeSitu0,
  kXeSitu1,
  kXeQuantH0,
  kXeQuantH1,
  kXeDown0,
  kXeDown1,
  kXeSum0,
  kXeSum1,
  kXeCount
};

hipEvent_t* ExpertEvents() {
  static hipEvent_t ev[kXeCount] = {nullptr};
  static bool init = false;
  if (!init) {
    for (int i = 0; i < kXeCount; ++i) {
      if (hipEventCreate(&ev[i]) != hipSuccess) {
        ev[i] = nullptr;
      }
    }
    init = true;
  }
  return ev;
}

inline void ExpertRec(int slot, hipStream_t stream) {
  if (!ExpertProfileOn()) {
    return;
  }
  hipEvent_t ev = ExpertEvents()[slot];
  if (ev != nullptr) {
    (void)hipEventRecord(ev, stream);
  }
}

float ExpertMs(int first, int last) {
  float ms = 0.0F;
  (void)hipEventElapsedTime(&ms, ExpertEvents()[first], ExpertEvents()[last]);
  return ms;
}

__global__ void SituCountBits(const int* __restrict__ a, const int* __restrict__ b,
                              int n, int* __restrict__ bad) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n && a[i] != b[i]) {
    atomicAdd(bad, 1);
  }
}

int LaunchToday(bool use64, int qtype, const void* W, std::size_t stride,
               const int* ge, const int* goff, const int* gcnt, const int* gzp,
               const int* gzb, const int* hdr, int max_tiles, const void* q8,
               float* yout, const float* scale, int k_in, int n_out) {
  const int rc =
      use64 ? superroc_fp4_wmma_gemm_grp64_dev(qtype, W, stride, ge, goff, gcnt, gzp,
                                               hdr, max_tiles, q8, yout, scale, k_in,
                                               n_out, gzb)
            : superroc_fp4_wmma_gemm_grp_bk_dev(qtype, W, stride, ge, goff, gcnt, gzp,
                                               hdr, max_tiles, q8, yout, scale, k_in,
                                               n_out, /*bk=*/4);
  return rc == SUPERROC_FP4_OK ? SUPERROC_FP4_OK : SUPERROC_FP4_ERR_HIP;
}

// Small groups on the 16-token kernel, large groups on the 64-token kernel.
// The two lists are disjoint in grp_off, so the writes do not overlap.
int LaunchSplit(int qtype, const void* W, std::size_t stride, int max_tiles,
                const void* q8, float* yout, const float* scale, int k_in,
                int n_out) {
  SituScratch& s = Scratch();
  int rc = superroc_fp4_wmma_gemm_grp16_zb_dev(
      qtype, W, stride, s.sm_e.As<int>(), s.sm_off.As<int>(), s.sm_cnt.As<int>(),
      s.sm_zp.As<int>(), s.sm_hdr.As<int>(), max_tiles, q8, yout, scale, k_in,
      n_out, s.sm_zb.As<int>());
  if (rc != SUPERROC_FP4_OK) {
    return SUPERROC_FP4_ERR_HIP;
  }
  rc = superroc_fp4_wmma_gemm_grp64_dev(
      qtype, W, stride, s.lg_e.As<int>(), s.lg_off.As<int>(), s.lg_cnt.As<int>(),
      s.lg_zp.As<int>(), s.lg_hdr.As<int>(), max_tiles, q8, yout, scale, k_in,
      n_out, s.lg_zb.As<int>());
  return rc == SUPERROC_FP4_OK ? SUPERROC_FP4_OK : SUPERROC_FP4_ERR_HIP;
}

int CmpOut(const float* got, const float* ref, int nfloat, const char* kind,
           int tokens) {
  int* bad = Scratch().cmp_bad.As<int>();
  if (hipMemsetAsync(bad, 0, sizeof(int), nullptr) != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  const int blocks = (nfloat + 255) / 256;
  SituCountBits<<<static_cast<unsigned>(blocks), 256>>>(
      reinterpret_cast<const int*>(got), reinterpret_cast<const int*>(ref), nfloat,
      bad);
  int host = -1;
  if (hipMemcpy(&host, bad, sizeof(int), hipMemcpyDeviceToHost) != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  std::printf("INK_EXPERT_CMP kind=%s tokens=%d nfloat=%d bad=%d\n", kind, tokens,
              nfloat, host);
  std::fflush(stdout);
  return host == 0 ? SUPERROC_FP4_OK : SUPERROC_FP4_ERR_ARG;
}

// cmp: today's launch, then the split, bitwise. Otherwise one path.
int RunGemm(bool split, bool use64, bool cmp, int qtype, const void* W,
            std::size_t stride, const int* ge, const int* goff, const int* gcnt,
            const int* gzp, const int* gzb, const int* hdr, int max_tiles,
            const void* q8, float* yout, float* yref, const float* scale, int k_in,
            int n_out, int nfloat, const char* kind, int tokens) {
  if (!cmp) {
    return split ? LaunchSplit(qtype, W, stride, max_tiles, q8, yout, scale, k_in,
                                n_out)
                 : LaunchToday(use64, qtype, W, stride, ge, goff, gcnt, gzp, gzb,
                               hdr, max_tiles, q8, yout, scale, k_in, n_out);
  }
  int rc = LaunchToday(use64, qtype, W, stride, ge, goff, gcnt, gzp, gzb, hdr,
                       max_tiles, q8, yout, scale, k_in, n_out);
  if (rc != SUPERROC_FP4_OK) {
    return rc;
  }
  const std::size_t bytes = static_cast<std::size_t>(nfloat) * sizeof(float);
  if (hipMemcpyAsync(yref, yout, bytes, hipMemcpyDeviceToDevice, nullptr) !=
          hipSuccess ||
      hipMemsetAsync(yout, 0, bytes, nullptr) != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  rc = LaunchSplit(qtype, W, stride, max_tiles, q8, yout, scale, k_in, n_out);
  if (rc != SUPERROC_FP4_OK) {
    return rc;
  }
  return CmpOut(yout, yref, nfloat, kind, tokens);
}

int ExpertReport(int m, int n_used, int qtype, bool use64, int split_t,
                 const int* grp_cnt, const int* hdr_dev) {
  if (hipDeviceSynchronize() != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  const float group_ms = ExpertMs(kXeGroup0, kXeGroup1);
  const float quantx_ms = ExpertMs(kXeQuantX0, kXeQuantX1);
  const float gateup_ms = ExpertMs(kXeGateUp0, kXeGateUp1);
  const float situ_ms = ExpertMs(kXeSitu0, kXeSitu1);
  const float quanth_ms = ExpertMs(kXeQuantH0, kXeQuantH1);
  const float down_ms = ExpertMs(kXeDown0, kXeDown1);
  const float sum_ms = ExpertMs(kXeSum0, kXeSum1);
  int hdr_host[SUPERROC_FP4_LS1_HDR_WORDS] = {0, 0, 0, 0};
  if (hipMemcpy(hdr_host, hdr_dev, sizeof(hdr_host), hipMemcpyDeviceToHost) !=
      hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  const int ng = hdr_host[SUPERROC_FP4_LS1_HDR_NGROUPS];
  if (ng < 0 || ng > 4096) {
    return SUPERROC_FP4_ERR_ARG;
  }
  std::vector<int> cnt(static_cast<std::size_t>(ng), 0);
  if (ng > 0 &&
      hipMemcpy(cnt.data(), grp_cnt, static_cast<std::size_t>(ng) * sizeof(int),
                hipMemcpyDeviceToHost) != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  int buckets[6] = {0, 0, 0, 0, 0, 0};
  long long tok[6] = {0, 0, 0, 0, 0, 0};
  long long waste64 = 0;
  long long waste16 = 0;
  for (int c : cnt) {
    int b = 5;
    if (c <= 16) {
      b = 0;
    } else if (c <= 32) {
      b = 1;
    } else if (c <= 48) {
      b = 2;
    } else if (c <= 64) {
      b = 3;
    } else if (c <= 128) {
      b = 4;
    }
    ++buckets[b];
    tok[b] += c;
    waste64 += static_cast<long long>(((c + 63) / 64) * 64 - c);
    waste16 += static_cast<long long>(((c + 15) / 16) * 16 - c);
  }
  SuperrocFp4ExpertProf& sum = g_ink_expert_prof;
  ++sum.calls;
  sum.gateup_ms += gateup_ms;
  sum.down_ms += down_ms;
  sum.grp_1_16 += buckets[0];
  sum.grp_17_32 += buckets[1];
  sum.grp_33_48 += buckets[2];
  sum.grp_49_64 += buckets[3];
  sum.grp_65_128 += buckets[4];
  sum.grp_129_256 += buckets[5];
  sum.tok_1_16 += tok[0];
  sum.tok_17_32 += tok[1];
  sum.tok_33_48 += tok[2];
  sum.tok_49_64 += tok[3];
  sum.tok_65_128 += tok[4];
  sum.tok_129_256 += tok[5];
  sum.waste64 += waste64;
  sum.waste16 += waste16;
  static long long call = 0;
  std::printf(
      "INK_EXPERT call=%lld tokens=%d slots=%d use64=%d split=%d qtype=%d "
      "group_ms=%.4f quantx_ms=%.4f gateup_ms=%.4f situ_ms=%.4f quanth_ms=%.4f "
      "down_ms=%.4f combine_ms=%.4f n_groups=%d "
      "g1_16=%d g17_32=%d g33_48=%d g49_64=%d g65_128=%d g129_256=%d "
      "t1_16=%lld t17_32=%lld t33_48=%lld t49_64=%lld t65_128=%lld t129_256=%lld "
      "waste64=%lld waste16=%lld\n",
      ++call, m, m * n_used, use64 ? 1 : 0, split_t, qtype, group_ms, quantx_ms,
      gateup_ms, situ_ms, quanth_ms, down_ms, sum_ms, ng, buckets[0], buckets[1],
      buckets[2], buckets[3], buckets[4], buckets[5], tok[0], tok[1], tok[2],
      tok[3], tok[4], tok[5], waste64, waste16);
  std::fflush(stdout);
  return SUPERROC_FP4_OK;
}

// One prompt-pass MoE call over m tokens: group (token, slot) pairs by expert
// on the device, run the grouped W8A8 GEMM with n = 2*n_ff rows against the
// merged gate_up (expert stride 2*n_ff rows), SITU the slot outputs, quantize
// h, run the down GEMM scaled by the router weights, and combine the slots in
// ascending slot order (superroc_fp4_slot_gather_sum: deterministic, no
// atomics). SUPERROC_FP4_MOE_SPLIT=16/32/48 launches groups with cnt <= T on
// the 16-token kernel and the rest on the 64-token kernel (two launches per
// GEMM). Unset uses T=16. SUPERROC_FP4_MOE_SPLIT=0 is today's single launch.
int RoutedCall(int qtype, const void* gate_up, const void* down,
               const float* x, const int* ids, const float* weights, int m,
               int n_used, int n_expert, int k, int n_ff, float beta, float lb,
               float* y, hipStream_t stream, SuperrocFp4GateUpFn gate_up_fn,
               void* gate_up_ctx, SuperrocFp4DownFn down_fn,
               void* down_ctx, int act) {
  SituScratch& s = Scratch();
  const int slots = m * n_used;
  const int grp_capacity = n_expert + slots / kGroupCap + 2;
  if (s.slot_tok.bytes < static_cast<std::size_t>(slots) * sizeof(int) ||
      s.grp_e.bytes < static_cast<std::size_t>(grp_capacity) * sizeof(int)) {
    return SUPERROC_FP4_ERR_ARG;
  }
  // Merged gate_up: expert e owns rows [e*2*n_ff, (e+1)*2*n_ff) of k floats.
  const std::size_t stride_gu =
      static_cast<std::size_t>(n_ff) * 2 * superroc_fp4_row_bytes(qtype, k);
  // Down: expert e owns k rows of n_ff floats.
  const std::size_t stride_ff =
      static_cast<std::size_t>(k) * superroc_fp4_row_bytes(qtype, n_ff);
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
  float* gu_e = s.gu_e.As<float>();
  float* hs = s.hs.As<float>();
  float* down_e = s.down_e.As<float>();
  if (Q8Bytes(max_tiles, k) > s.q8_e.bytes ||
      Q8Bytes(max_tiles, n_ff) > s.q8_h.bytes) {
    std::fprintf(stderr, "SITU prefill grouped tiles rejected slots=%d tokens=%d\n",
                 slots, m);
    return SUPERROC_FP4_ERR_ARG;
  }
  const int split_t = MoeSplitT();
  if (split_t < 0) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const bool cmp = ExpertCmpOn();
  if (gate_up_fn != nullptr && cmp) {
    std::fprintf(stderr,
                 "SITU prefill: SUPERROC_INK_EXPERT_CMP=1 needs the W8A8 gate/up path\n");
    return SUPERROC_FP4_ERR_ARG;
  }
  if (down_fn != nullptr && cmp) {
    std::fprintf(stderr,
                 "SITU prefill: SUPERROC_INK_EXPERT_CMP=1 needs the W8A8 down path\n");
    return SUPERROC_FP4_ERR_ARG;
  }
  if (cmp && split_t == 0) {
    std::fprintf(stderr,
                 "SITU prefill: SUPERROC_INK_EXPERT_CMP=1 needs "
                 "SUPERROC_FP4_MOE_SPLIT 16, 32, or 48\n");
    return SUPERROC_FP4_ERR_ARG;
  }
  const long long nfloat_gu = static_cast<long long>(slots) * 2 * n_ff;
  const long long nfloat_dn = static_cast<long long>(slots) * k;
  if (nfloat_gu > 0x7fffffffLL || nfloat_dn > 0x7fffffffLL) {
    return SUPERROC_FP4_ERR_ARG;
  }
  int rc = OnNull(stream, [&] {
    ExpertRec(kXeGroup0, nullptr);
    const int grc = superroc_fp4_moe_group_batch32k(
        ids, weights, nullptr, m, n_used, n_used, n_expert, kGroupCap, slot_tok,
        slot_w, token_slots, grp_e, grp_off, grp_cnt, grp_zp, slot_dest,
        grp_capacity, slots, hdr_dev);
    ExpertRec(kXeGroup1, nullptr);
    return grc;
  });
  if (rc != SUPERROC_FP4_OK) return rc;
  if (s.gu_e.bytes <
          static_cast<std::size_t>(slots) * 2 * n_ff * sizeof(float) ||
      s.hs.bytes < static_cast<std::size_t>(slots) * n_ff * sizeof(float) ||
      s.down_e.bytes <
          static_cast<std::size_t>(slots) * k * sizeof(float)) {
    return SUPERROC_FP4_ERR_ARG;
  }
  if (split_t > 0 &&
      s.sm_e.bytes < static_cast<std::size_t>(grp_capacity) * sizeof(int)) {
    return SUPERROC_FP4_ERR_ARG;
  }
  // 64-token blocks when the average group holds >= 32 tokens (same host-known
  // bound gate as the KAT TU; both GEMM paths are bit-identical). The split
  // path builds its own prefixes and does not use this one, except the compare
  // which still runs today's launch.
  const bool use64 = Grp64Enabled() && max_tiles >= 2 * grp_capacity;
  if (use64 && (split_t == 0 || cmp)) {
    rc = OnNull(stream, [&] {
      return superroc_fp4_moe_group_blocks_dev(grp_cnt, hdr_dev, 64, grp_zb, stream);
    });
    if (rc != SUPERROC_FP4_OK) return rc;
  }
  if (split_t > 0) {
    rc = OnNull(stream, [&] {
      return superroc_fp4_moe_group_split_dev(
          grp_e, grp_off, grp_cnt, grp_zp, hdr_dev, split_t, s.sm_e.As<int>(),
          s.sm_off.As<int>(), s.sm_cnt.As<int>(), s.sm_zp.As<int>(),
          s.sm_zb.As<int>(), s.sm_hdr.As<int>(), s.lg_e.As<int>(),
          s.lg_off.As<int>(), s.lg_cnt.As<int>(), s.lg_zp.As<int>(),
          s.lg_zb.As<int>(), s.lg_hdr.As<int>(), stream);
    });
    if (rc != SUPERROC_FP4_OK) return rc;
  }
  if (cmp) {
    rc = s.cmp_gu.Need(static_cast<std::size_t>(nfloat_gu) * sizeof(float));
    if (rc != SUPERROC_FP4_OK) return rc;
    rc = s.cmp_down.Need(static_cast<std::size_t>(nfloat_dn) * sizeof(float));
    if (rc != SUPERROC_FP4_OK) return rc;
    rc = s.cmp_bad.Need(sizeof(int));
    if (rc != SUPERROC_FP4_OK) return rc;
  }
  const bool split = split_t > 0;
  rc = OnNull(stream, [&]() -> int {
    ExpertRec(kXeQuantX0, nullptr);
    if (gate_up_fn != nullptr) {
      // the hook replaces wmma_quant(x) + RunGemm("gate"). It runs on the
      // null stream and writes gu_e[p * 2*n_ff + c] for every live position.
      // GateUp0 is recorded first so the gateup window spans the whole hook.
      ExpertRec(kXeGateUp0, nullptr);
      const int grc = gate_up_fn(gate_up_ctx, x, ids, token_slots, m, n_used,
                                 n_expert, k, 2 * n_ff, gu_e);
      ExpertRec(kXeQuantX1, nullptr);
      ExpertRec(kXeGateUp1, nullptr);
      return grc;
    }
    if (superroc_fp4_wmma_quant(x, slot_tok, slot_dest, s.q8_e.p, slots, k) !=
        SUPERROC_FP4_OK) {
      return SUPERROC_FP4_ERR_HIP;
    }
    ExpertRec(kXeQuantX1, nullptr);
    ExpertRec(kXeGateUp0, nullptr);
    const int grc = RunGemm(
        split, use64, cmp, qtype, gate_up, stride_gu, grp_e, grp_off, grp_cnt,
        grp_zp, grp_zb, hdr_dev, max_tiles, s.q8_e.p, gu_e, s.cmp_gu.As<float>(),
        nullptr, k, 2 * n_ff, static_cast<int>(nfloat_gu), "gate", m);
    ExpertRec(kXeGateUp1, nullptr);
    return grc;
  });
  if (rc != SUPERROC_FP4_OK) return rc;
  ExpertRec(kXeSitu0, stream);
  rc = act == kActGelu ? GeluLaunchMerged(gu_e, hs, slots, n_ff, stream)
                       : SituLaunchMerged(gu_e, hs, slots, n_ff, beta, lb, stream);
  ExpertRec(kXeSitu1, stream);
  if (rc != SUPERROC_FP4_OK) return rc;
  rc = OnNull(stream, [&]() -> int {
    // The down hook replaces wmma_quant(hs) + RunGemm("down") +
    // slot_gather_sum; it runs on the null stream and writes y for every
    // token. Every profile event is still recorded (the quant and sum
    // windows are empty) so the expert report reads valid events.
    if (down_fn != nullptr) {
      ExpertRec(kXeQuantH0, nullptr);
      ExpertRec(kXeQuantH1, nullptr);
      ExpertRec(kXeDown0, nullptr);
      const int drc = down_fn(down_ctx, hs, slot_w, token_slots, m, n_used,
                              n_expert, n_ff, k, down_e, y);
      ExpertRec(kXeDown1, nullptr);
      if (drc != SUPERROC_FP4_OK) {
        return drc;
      }
      ExpertRec(kXeSum0, nullptr);
      ExpertRec(kXeSum1, nullptr);
      return SUPERROC_FP4_OK;
    }
    ExpertRec(kXeQuantH0, nullptr);
    if (superroc_fp4_wmma_quant(hs, nullptr, slot_dest, s.q8_h.p, slots, n_ff) !=
        SUPERROC_FP4_OK) {
      return SUPERROC_FP4_ERR_HIP;
    }
    ExpertRec(kXeQuantH1, nullptr);
    ExpertRec(kXeDown0, nullptr);
    const int grc = RunGemm(
        split, use64, cmp, qtype, down, stride_ff, grp_e, grp_off, grp_cnt, grp_zp,
        grp_zb, hdr_dev, max_tiles, s.q8_h.p, down_e, s.cmp_down.As<float>(),
        slot_w, n_ff, k, static_cast<int>(nfloat_dn), "down", m);
    ExpertRec(kXeDown1, nullptr);
    if (grc != SUPERROC_FP4_OK) {
      return grc;
    }
    ExpertRec(kXeSum0, nullptr);
    if (superroc_fp4_slot_gather_sum(down_e, token_slots, y, n_used, k, m) !=
        SUPERROC_FP4_OK) {
      return SUPERROC_FP4_ERR_HIP;
    }
    ExpertRec(kXeSum1, nullptr);
    return SUPERROC_FP4_OK;
  });
  if (rc == SUPERROC_FP4_OK && ExpertProfileOn()) {
    rc = ExpertReport(m, n_used, qtype, use64, split_t, grp_cnt, hdr_dev);
  }
  return rc;
}

}  // namespace

// Weighted slot gather: superroc_fp4_k_slot_gather_sum (superroc_fp4_gemm.hip)
// with ONE change: each slot row is scaled by its router weight.
__global__ void superroc_fp4_k_slot_gather_wsum(
    const float* __restrict__ partials, const float* __restrict__ slot_w,
    const int* __restrict__ slot, float* __restrict__ y, int n_used, int k) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const std::size_t t = blockIdx.x;
  const int* ts = slot + t * static_cast<std::size_t>(n_used);
  for (int r = static_cast<int>(threadIdx.x); r < k;
       r += static_cast<int>(blockDim.x)) {
    float a = 0.0f;
    for (int s = 0; s < n_used; ++s) {
      a += slot_w[ts[s]] * partials[static_cast<std::size_t>(ts[s]) *
                                        static_cast<std::size_t>(k) +
                                    static_cast<std::size_t>(r)];
    }
    y[t * static_cast<std::size_t>(k) + static_cast<std::size_t>(r)] = a;
  }
}

int superroc_fp4_slot_gather_wsum(const float* partials, const float* slot_w,
                                  const int* slot, float* y, int n_used,
                                  int k, int n_tokens) {
  if (partials == nullptr || slot_w == nullptr || slot == nullptr ||
      y == nullptr || n_used <= 0 || k <= 0 || n_tokens <= 0) {
    return SUPERROC_FP4_ERR_ARG;
  }
  superroc_fp4_k_slot_gather_wsum<<<static_cast<unsigned>(n_tokens), 256>>>(
      partials, slot_w, slot, y, n_used, k);
  return hipGetLastError() == hipSuccess ? SUPERROC_FP4_OK : SUPERROC_FP4_ERR_HIP;
}

void superroc_fp4_expert_prof_reset() {
  g_ink_expert_prof = SuperrocFp4ExpertProf{};
}

SuperrocFp4ExpertProf superroc_fp4_expert_prof_get() { return g_ink_expert_prof; }

int superroc_fp4_moe_prefill_situ(int qtype, const void* gate_up,
                                  const void* down, const float* x,
                                  const int* ids_d, const float* w_d,
                                  int n_tokens, int n_used, int n_expert, int k,
                                  int n_ff, float beta, float lb, float* y,
                                  hipStream_t stream) {
  return superroc_fp4_moe_prefill_situ_ex(qtype, gate_up, down, x, ids_d, w_d,
                                          n_tokens, n_used, n_expert, k, n_ff,
                                          beta, lb, y, stream, nullptr,
                                          nullptr, nullptr, nullptr);
}

namespace {

int PrefillCall(int qtype, const void* gate_up, const void* down,
                const float* x, const int* ids_d, const float* w_d,
                int n_tokens, int n_used, int n_expert, int k, int n_ff,
                float beta, float lb, float* y, hipStream_t stream,
                SuperrocFp4GateUpFn gate_up_fn, void* gate_up_ctx,
                SuperrocFp4DownFn down_fn, void* down_ctx, int act) {
  if (gate_up == nullptr || down == nullptr || x == nullptr ||
      ids_d == nullptr || w_d == nullptr || y == nullptr) {
    return SUPERROC_FP4_ERR_ARG;
  }
  int rc = CheckShape(qtype, n_tokens, n_used, n_expert, k, n_ff);
  if (rc != SUPERROC_FP4_OK) return rc;
  if (stream != nullptr) {
    rc = Drain(stream);
    if (rc != SUPERROC_FP4_OK) return rc;
  }
  rc = Scratch().Ensure(n_tokens, n_used, n_expert, k, n_ff);
  if (rc != SUPERROC_FP4_OK) return rc;
  // One zeroing of the device header per call; batch32k only ever
  // sets STATUS (sticky ERR), so a single D2H after the call sees it.
  // Synchronous (16 bytes), hence ordered before the default-stream grouper;
  // for a caller on that stream it is one more step of it.
  const std::size_t hdr_bytes = SUPERROC_FP4_LS1_HDR_WORDS * sizeof(int);
  if ((stream == nullptr
           ? hipMemsetAsync(Scratch().hdr.As<int>(), 0, hdr_bytes, nullptr)
           : hipMemset(Scratch().hdr.As<int>(), 0, hdr_bytes)) != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  rc = RoutedCall(qtype, gate_up, down, x, ids_d, w_d, n_tokens, n_used,
                  n_expert, k, n_ff, beta, lb, y, stream, gate_up_fn,
                  gate_up_ctx, down_fn, down_ctx, act);
  if (rc != SUPERROC_FP4_OK) return rc;
  // The single host read of the call's header. A non-OK status fails
  // the call with the existing message.
  int hdr_host[SUPERROC_FP4_LS1_HDR_WORDS] = {0, 0, 0, 0};
  if (hipMemcpy(hdr_host, Scratch().hdr.As<int>(),
                SUPERROC_FP4_LS1_HDR_WORDS * sizeof(int),
                hipMemcpyDeviceToHost) != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  if (hdr_host[SUPERROC_FP4_LS1_HDR_STATUS] != SUPERROC_FP4_OK) {
    std::fprintf(stderr, "SITU prefill grouped routing rejected status=%d tokens=%d\n",
                 hdr_host[SUPERROC_FP4_LS1_HDR_STATUS], n_tokens);
    return SUPERROC_FP4_ERR_ARG;
  }
  return SUPERROC_FP4_OK;
}

}  // namespace

int superroc_fp4_moe_prefill_situ_ex(int qtype, const void* gate_up,
                                      const void* down, const float* x,
                                      const int* ids_d, const float* w_d,
                                      int n_tokens, int n_used, int n_expert,
                                      int k, int n_ff, float beta, float lb,
                                      float* y, hipStream_t stream,
                                      SuperrocFp4GateUpFn gate_up_fn,
                                      void* gate_up_ctx,
                                      SuperrocFp4DownFn down_fn,
                                      void* down_ctx) {
  return PrefillCall(qtype, gate_up, down, x, ids_d, w_d, n_tokens, n_used,
                     n_expert, k, n_ff, beta, lb, y, stream, gate_up_fn,
                     gate_up_ctx, down_fn, down_ctx, kActSitu);
}

int superroc_fp4_moe_prefill_gelu(int qtype, const void* gate_up,
                                  const void* down, const float* x,
                                  const int* ids_d, const float* w_d,
                                  int n_tokens, int n_used, int n_expert, int k,
                                  int n_ff, float* y, hipStream_t stream) {
  return PrefillCall(qtype, gate_up, down, x, ids_d, w_d, n_tokens, n_used,
                     n_expert, k, n_ff, 0.0f, 0.0f, y, stream, nullptr,
                     nullptr, nullptr, nullptr, kActGelu);
}
