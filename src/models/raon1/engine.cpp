// engine.cpp — the Raon-1 mini ROCm executor. See engine.hpp.
//
// The decode step issues reference.cpp's operators in the same order, so a
// GPU trace and a CPU-oracle trace line up op by op:
//   embedding -> 4 streams -> per block: HcPre(attn) -> mix -> attn_norm ->
//   RDA | MLA -> HcPost -> HcPre(ffn) -> mix -> ffn_norm -> dense | MoE ->
//   HcPost -> next block; then the stream mean, result_norm and the
//   output GEMV.
// The RDA block is ling3's KDA (n_head 40, the negated decay-gate sign
// sigmoid(-((f + dt_bias) * a_exp)), gate_lower_bound
// from the artifact); the MLA block is ling3's absorbed NoPE attention. Every
// projection is the qwen package's GEMV; the router is inkling2's fused
// sigmoid+bias top-k with norm eps 1e-20 and scale 1; SiTU is inkling2's SiTU
// kernel. The new kernels are the hyper-connections, the erase/write gate and
// the merged gate|up expert projection (raon1_kernels.hip).
//
// On the Q4_K_M artifact the projections decode Q4_K / Q6_K inside the qwen
// GEMV (kHipQuantDirect), the expert gate|up goes through the qwen row-dot
// on Q4_K, the Q5_0 expert down through raon1_kernels' block decode, the
// Q4_K embedding row through the qwen sub16 decoder, and the MLA wk_b / wv_b
// are dequantized to F32 at load.
//
// The batched prompt pass (Model::Prefill) runs the same walk over a chunk
// of tokens: every projection through the qwen prefill GEMM (the W8A8 WMMA
// kernel on Q8_0 / Q4_K / Q6_K weights with Q8_1 activations, the raon1 F32
// tile on the BF16-born weights), ling3's prefill conv / gate / out-norm and
// its token-parallel attention, the delta scan token-sequential inside the
// chunk as ling3's own prefill runs it, the hyper-connections and the
// erase/write gate per token, and the MoE routed in eight-row groups, sorted
// by expert and run as one grouped GEMM per expert. The head's last row goes
// through the decode GEMV so the greedy continuation starts from the decode
// step's own logits.
//
// Weight layout: the q / k / v projections, the f_a / beta / rda projections,
// every gate|up pair (the dense FFN, the shared expert, the routed experts)
// and the experts' gate|up stacks are uploaded as single stacks so one GEMV /
// GEMM produces the [gate | up] SiTU slot layout and the three conv inputs.
// A GEMV row is independent of the matrix it sits in, so the decode step's
// numbers are the separate tensors' numbers.

#include "src/models/raon1/engine.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include "src/core/hip_launch_check.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/inkling2/hip/inkling2_kernels.hpp"
#include "src/models/inkling2/hip/inkling2_router_fused.hpp"
#include "src/models/ling3/kernels/ling3_kda.hpp"
#include "src/models/ling3/kernels/ling3_mla.hpp"
#include "src/models/ling3/kernels/ling3_mla_fw.hpp"
#include "src/models/ling3/kernels/ling3_mla_w2.hpp"
#include "src/models/ling3/kernels/ling3_moe_group.hpp"
#include "src/models/ling3/kernels/ling3_ops.hpp"
#include "src/models/ling3/kernels/ling3_wmma.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/raon1/raon1_kernels.hpp"
#include "src/models/raon1/raon1_router_batch.hpp"
#include "src/models/raon1/raon1_router_gemm.hpp"
#include "src/models/raon1/weights.hpp"

namespace superroc::models::raon1 {

bool BatchedPrefillEnabled() {
  const char* env = std::getenv("SUPERROC_RAON_BATCHED_PREFILL");
  return env == nullptr || std::strcmp(env, "0") != 0;
}

namespace {

namespace qh = ::superroc::hip;
namespace rk = ::superroc::models::raon1::gpu;

using core::GgmlType;

constexpr std::size_t kPad = 64;

/// Tokens per chunk of the batched prompt pass; the session scratch is sized
/// for it. A larger chunk reads the routed experts' weights once per chunk
/// instead of once per default chunk, at a scratch cost proportional to the
/// chunk length.
constexpr std::uint32_t kPrefillChunk = 512;
/// Largest chunk a session's scratch may be sized for: the scratch grows by
/// about 0.68 MiB per token, so this bound keeps it inside a few GiB.
constexpr std::uint32_t kPrefillChunkMax = 8192;
/// Rows per attention sub-batch of the prompt pass (ling3's own bound on the
/// score scratch).
constexpr int kMlaTokBatch = 64;
/// Widest K of a grouped dense projection: the block-0 dense down reads
/// 12032 columns (K = feed_forward_length); the grouped activation scratch
/// is sized for it.
constexpr int kDenseGroupKMax = 12032;

/// The session's prompt-pass scratch (BatchBufs) is sized for the chunk length;
/// the length itself is published as PrefillChunkTokens() below so the serve
/// snapshot boundary can align with it.

/// SUPERROC_RAON1_PF_EXP16=1 runs the prompt pass's Q8_0 batch GEMMs wider
/// than eight rows through the sixteen-row exact kernel: one launch per
/// sixteen rows, so each weight block is read once per sixteen rows instead
/// of the qwen launcher's eight-row split (the same per-row arithmetic at
/// every batch width). Unset keeps the launcher's own widths exactly.
bool PrefillExpertRows16() {
  static const bool on = [] {
    const char* env = std::getenv("SUPERROC_RAON1_PF_EXP16");
    return env != nullptr && std::strcmp(env, "1") == 0;
  }();
  return on;
}

/// SUPERROC_RAON1_PF_MOE_GRP=1 routes the prompt pass's routed experts
/// through the device-grouped W8A8 int8-WMMA GEMM (Ling's method): tokens
/// grouped by expert on the device, one grouped GEMM per (layer, chunk) for
/// gate|up and one for down, instead of one exact-fp32 GEMM per expert. The
/// Q8_1 activations make it not bit-exact; the gates are the six texts, the
/// perplexity and the per-layer MoE comparison. Gate|up may be Q8_0 or Q4_K,
/// down may be Q8_0 or Q5_0; any other tensor type keeps the exact path.
/// Unset keeps the exact path.
bool PrefillMoeGrouped() {
  static const bool on = [] {
    const char* env = std::getenv("SUPERROC_RAON1_PF_MOE_GRP");
    return env != nullptr && std::strcmp(env, "1") == 0;
  }();
  return on;
}

/// SUPERROC_RAON1_PF_DENSE_GRP=1 runs the prompt pass's dense projections
/// (the shared-expert down, the delta-rule output, the attention gate / q_b /
/// output maps, the delta-rule wqkv / w_g, the shared-expert gate_up, the
/// attention wq_a / wkv_a, the block-0 dense gate_up / down, the all-logits
/// head) as one
/// grouped W8A8 int8-WMMA GEMM per projection per layer-chunk with a single
/// group holding every row of the chunk, through the same kernels the grouped
/// MoE route uses (Q8_0, Q4_K, Q5_0, Q6_K fetches).
/// =2 runs the same projections through the chassis pre-quantized W8A8 route
/// instead (one Q8_1 quantisation of the chunk, one dense GEMM per
/// projection); Q8_0, Q4_K and Q6_K take that route, any other weight type
/// keeps the =1 form. Consecutive projections that read the same rows (the
/// delta-rule wqkv and w_g, both on the attention-normed residual) share one
/// quantisation of that input; the shared expert's gate and up are one fused
/// tensor, one call. Any weight type those kernels do not decode keeps
/// the exact path. Unset keeps the exact path for every projection.
int PrefillDenseGrouped() {
  static const int mode = [] {
    const char* env = std::getenv("SUPERROC_RAON1_PF_DENSE_GRP");
    if (env != nullptr && std::strcmp(env, "2") == 0)
      return 2;
    if (env != nullptr && std::strcmp(env, "1") == 0)
      return 1;
    return 0;
  }();
  return mode;
}

/// SUPERROC_RAON1_PF_DELTA2=1 runs the prompt pass's gated delta-rule scan
/// through the lane-spread kernel (ling3_kda_scan2.hip: one block per head
/// and 16 value columns, the key axis over lanes, eg precomputed by the
/// gate) instead of the reference scan_kernel: same arithmetic up to f32
/// reassociation (the bench holds max rel diff at 1e-6). Unset keeps the
/// reference scan exactly.
bool PrefillDelta2() {
  static const bool on = [] {
    const char* env = std::getenv("SUPERROC_RAON1_PF_DELTA2");
    return env != nullptr && std::strcmp(env, "1") == 0;
  }();
  return on;
}

/// SUPERROC_RAON1_PF_DENSE_SHADOW=1 (with the dense grouped route on): each
/// grouped projection site also runs the exact GEMM on the same input and
/// prints the per-layer cosine and max relative error, so the same-input
/// comparison shows the grouped call's own error, not the drift the earlier
/// blocks passed down. Unset runs only the live route.
bool DenseShadow() {
  static const bool on = [] {
    const char* env = std::getenv("SUPERROC_RAON1_PF_DENSE_SHADOW");
    return env != nullptr && std::strcmp(env, "1") == 0;
  }();
  return on;
}

/// SUPERROC_RAON1_MOE_DUMP=<path>: append one record per MoE block of the
/// first prompt chunk (position 0) -- uint32 layer, uint32 rows, then
/// rows * hidden_size float32 of the routed-expert output -- for the per-layer
/// on/off comparison. Empty (the default) writes nothing.
const char* MoeDumpPath() {
  static const char* path = [] {
    const char* env = std::getenv("SUPERROC_RAON1_MOE_DUMP");
    return (env != nullptr && env[0] != '\0') ? env : nullptr;
  }();
  return path;
}

/// SUPERROC_RAON1_MOE_DUMP_SHADOW=1 (with SUPERROC_RAON1_MOE_DUMP=<path>, and
/// the grouped route on): the exact per-expert route also runs, first, and
/// its output is what the block propagates and what <path> records; the
/// grouped route then runs on the same input into scratch and <path>.grp
/// records it. Every block's two records then share one input, so the
/// per-layer comparison shows the grouped route's own error, not the drift
/// the earlier blocks passed down. Unset: the dump records the live route.
bool MoeDumpShadow() {
  static const bool on = [] {
    const char* env = std::getenv("SUPERROC_RAON1_MOE_DUMP_SHADOW");
    return env != nullptr && std::strcmp(env, "1") == 0;
  }();
  return on;
}

/// The sub-group cap of ling3's device grouping: one 16-token tile never
/// spans two experts, and an expert's weight stack is re-read once per
/// ceil(count / 16) tiles.
constexpr int kMoeGroupCap = 64;

/// Workgroups the adaptive split-K slice targets (3x the 40 CUs, ling3's
/// default). Read once: the slice is then a pure function of n_pos.
constexpr int kMlaSplitkTargetWg = 120;

/// SUPERROC_RAON1_MLA_SPLITK=1 routes the decode MLA to ling3's split-K
/// ("flash decoding") attention. Unset (the default) keeps the serial
/// per-head kernel, so the switch is the only difference between the arms.
bool MlaSplitkEnabled() {
  static const bool on = [] {
    const char* env = std::getenv("SUPERROC_RAON1_MLA_SPLITK");
    return env != nullptr && std::strcmp(env, "1") == 0;
  }();
  return on;
}

/// SUPERROC_RAON1_MLA_ABSORB=1 routes the two MLA absorb matvecs (q_nope x
/// wk_b and the latent x wv_b de-absorption) out of the per-head split-K
/// kernels to one batched kernel each: one weight read per call for every
/// row of the step / verify chunk, from a row-transposed copy built at load.
/// Unset (the default) keeps the split-K kernels' own prep and reduce.
bool MlaAbsorbEnabled() {
  static const bool on = [] {
    const char* env = std::getenv("SUPERROC_RAON1_MLA_ABSORB");
    return env != nullptr && std::strcmp(env, "1") == 0;
  }();
  return on;
}

/// SUPERROC_RAON1_MLA_WIDE=1 routes the MLA split-K partial through ling3's
/// all-heads-in-one-workgroup kernel (one workgroup per slice holding every
/// head, 33..64 heads): in the m-row verify chunk and, with the absorb path,
/// in the decode step (SUPERROC_RAON1_MLA_WIDE_TARGET=N then picks the
/// slice). Unset (the default) keeps the head-shared kernel everywhere.
/// The m >= 2 partial is byte-identical to the grouped kernel's. The single
/// row's is not: the all-heads kernel sums 8 lanes x 72 dots per position
/// with an online softmax per position, the head-shared kernel 4 lanes x 144
/// dots over an 8-position LDS tile, so the values differ by ~1e-6 relative,
/// deterministically. The gates that cover the single-row path are the 6
/// greedy texts and the perplexity (raon1_mla_wide_test bits reports both).
bool MlaWideEnabled() {
  static const bool on = [] {
    const char* env = std::getenv("SUPERROC_RAON1_MLA_WIDE");
    return env != nullptr && std::strcmp(env, "1") == 0;
  }();
  return on;
}

/// SUPERROC_RAON1_MLA_WIDE_TARGET=N (with WIDE): pick the split-K slice so
/// the wide partial launch has about N workgroups; 0 keeps the decode
/// path's 120-workgroup target untouched.
int MlaWideTarget() {
  static const int target = [] {
    const char* env = std::getenv("SUPERROC_RAON1_MLA_WIDE_TARGET");
    if (env == nullptr) {
      return 0;
    }
    const int n = std::atoi(env);
    return n < 0 ? 0 : n;
  }();
  return target;
}

/// SUPERROC_RAON1_MLA_ABSORB_OUT_UNROLL=N: the kv loads mla_absorb_out issues
/// ahead of its accumulate chain -- 1, 4, 8 or 16, default 8 (1 is the
/// one-load-per-step statement, 4 the same order split into four preloaded
/// steps). Every unroll accumulates in ascending kv order with the same
/// expressions, so the output is bit-identical across them (the unit test
/// gates that).
int MlaAbsorbOutUnroll() {
  static const int unroll = [] {
    const char* env = std::getenv("SUPERROC_RAON1_MLA_ABSORB_OUT_UNROLL");
    const int n = env != nullptr ? std::atoi(env) : 8;
    if (n == 1 || n == 4 || n == 16) {
      return n;
    }
    return 8;
  }();
  return unroll;
}

/// SUPERROC_RAON1_MLA_W2=1 routes the token-parallel prefill attention to
/// ling3's two-pass WMMA absorbed-MLA path (kernels/ling3_mla_w2.hip) in
/// sub-batches whose head rows fit kMlaW2Rows. The staging is f16 while the
/// token kernel's score dots are f32, so the outputs are the same arithmetic
/// up to f16 rounding and NOT bit-identical: the served texts are the gate,
/// and any refused sub-batch falls back to mla_attn_tok on the same call.
bool MlaW2Enabled() {
  static const bool on = [] {
    const char* env = std::getenv("SUPERROC_RAON1_MLA_W2");
    return env != nullptr && std::strcmp(env, "1") == 0;
  }();
  return on;
}

/// SUPERROC_RAON1_MLA_W2_MIN: the chunk START position (st.pos) from which a
/// prompt chunk takes the W2 path. Below it the fp32 token kernel runs: W2's
/// per-token f16 staging (query pack, de-absorb) costs more than the attention
/// it saves, measured per chunk. Default from that data: the smallest
/// 512-token chunk start at which the W2 chunk is not slower (3072; the
/// chunk at 2560 still favours the token kernel, 786.52 vs 703.05 ms).
int MlaW2Min() {
  static const int v = [] {
    const char* env = std::getenv("SUPERROC_RAON1_MLA_W2_MIN");
    long v = env != nullptr ? std::strtol(env, nullptr, 10) : 3072;
    return v < 0 ? 0 : static_cast<int>(v);
  }();
  return v;
}

/// SUPERROC_RAON1_MLA_FW=1 routes a prompt chunk's MLA attention through
/// ling3's fused WMMA flash kernel (kernels/ling3_mla_fw.hip): one attention
/// launch per (layer, chunk), absorb/de-absorb as batched WMMA kernels around
/// it, nothing materialized in global memory. It reuses the same f16 k16/vt
/// staging (mla_w2_prep) as the W2 path. Unset keeps the proven token kernel
/// (and the W2 switch's own behavior). Any audit refusal falls back.
bool MlaFwEnabled() {
  static const bool on = [] {
    const char* env = std::getenv("SUPERROC_RAON1_MLA_FW");
    return env != nullptr && std::strcmp(env, "1") == 0;
  }();
  return on;
}

/// The largest row count the verification small-m path takes
/// (SUPERROC_RAON1_VERIFY_SMALLM=1): the speculative verify and commit
/// passes are at most 1 + the drafter's cap rows. Above it the batched pass
/// runs unchanged.
constexpr std::uint32_t kVerifySmallMRows = 8;

/// The routed-MoE part of a verification chunk up to this many rows runs the
/// decode step's expert kernels once per row (SUPERROC_RAON1_VERIFY_SMALLM).
/// The prompt pass's grouping costs a host round-trip per layer (moe_group's
/// offsets copy) and one batched GEMM launch per expert; measured at 6.82 /
/// 5.05 ms per row at m = 2 / 4 against a decode step's 4.56 ms, while
/// from m = 6 on the grouped weight sharing is cheaper, so the switch is 4.
constexpr std::uint32_t kMoeRowwiseRows = 4;

/// The most rows one ling3::mla_attn_splitk_m call takes; a longer chunk is
/// split into consecutive groups of at most this many rows.
constexpr int kMlaSplitkRows = 4;

/// Section buckets of the optional verification-chunk profile
/// (SUPERROC_RAON1_VERIFY_PROFILE=1); one device sync per mark.
enum class ProfileSection : int {
  kEmbed = 0,
  kHc,
  kDeltaProj,
  kDeltaScan,
  kDeltaMisc,
  kMlaProj,
  kMlaAttn,
  kDense,
  kRouter,
  kMoe,
  kShared,
  kHead,
  kCapture,
  kCount,
};

constexpr const char*
    kProfileSectionNames[static_cast<int>(ProfileSection::kCount)] = {
        "embed",    "hc",       "delta_proj", "delta_scan", "delta_misc",
        "mla_proj", "mla_attn", "dense",      "router",     "moe",
        "shared",   "head",     "capture"};

double SteadyMilliseconds() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

std::string HipError(const char* what) {
  return std::string(what) + ": " + hipGetErrorString(hipGetLastError());
}

void* DevAlloc(std::size_t bytes) {
  if (bytes == 0) {
    bytes = 1;
  }
  void* p = nullptr;
  if (hipMalloc(&p, bytes + kPad) != hipSuccess) {
    return nullptr;
  }
  return p;
}

/// Copy through one pinned 64 MiB bounce buffer, the same strategy the ling3
/// loader uses: a plain hipMemcpy out of the GGUF mmap makes HIP pin tens of
/// GiB of file-backed pages and stalls the load on this unified-memory box.
bool DevCopy(void* d, const void* s, std::size_t n) {
  if (n == 0) {
    return true;
  }
  constexpr std::size_t kChunk = std::size_t{64} << 20;
  static void* bounce = nullptr;
  if (bounce == nullptr &&
      hipHostMalloc(&bounce, kChunk, hipHostMallocDefault) != hipSuccess) {
    bounce = nullptr;
    return hipMemcpy(d, s, n, hipMemcpyHostToDevice) == hipSuccess;
  }
  auto* dst = static_cast<std::uint8_t*>(d);
  const auto* src = static_cast<const std::uint8_t*>(s);
  for (std::size_t off = 0; off < n; off += kChunk) {
    const std::size_t c = (n - off) < kChunk ? (n - off) : kChunk;
    std::memcpy(bounce, src + off, c);
    if (hipMemcpy(dst + off, bounce, c, hipMemcpyHostToDevice) != hipSuccess) {
      return false;
    }
  }
  return true;
}

void DevZero(void* p, std::size_t bytes) {
  if (p == nullptr || bytes == 0) {
    return;
  }
  static const std::vector<float> kZeros(1 << 20, 0.0F);
  std::size_t left = bytes;
  const std::uint8_t* src =
      reinterpret_cast<const std::uint8_t*>(kZeros.data());
  auto* dst = static_cast<std::uint8_t*>(p);
  const std::size_t chunk_max = kZeros.size() * sizeof(float);
  while (left > 0) {
    const std::size_t chunk = left < chunk_max ? left : chunk_max;
    (void)hipMemcpy(dst, src, chunk, hipMemcpyHostToDevice);
    dst += chunk;
    left -= chunk;
  }
}

void Bf16ToF32(const void* src, float* dst, std::size_t n) {
  const auto* s = static_cast<const std::uint8_t*>(src);
  for (std::size_t i = 0; i < n; ++i) {
    std::uint16_t h = 0;
    std::memcpy(&h, s + 2 * i, 2);
    const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
    std::memcpy(dst + i, &bits, 4);
  }
}

// ---------------------------------------------------------------------------
// Device-resident weights.
// ---------------------------------------------------------------------------
struct DevTensor {
  const void* p{nullptr};
  GgmlType type{GgmlType::kF32};
  std::uint64_t rows{0};
  std::uint64_t cols{0};
  std::uint64_t experts{1};
  /// Encoded bytes of one row as stored on the device.
  std::uint64_t row_bytes{0};

  /// Base of expert e's stacked matrix.
  [[nodiscard]] const std::uint8_t* Expert(std::uint64_t e) const noexcept {
    return static_cast<const std::uint8_t*>(p) +
           row_bytes * rows * static_cast<std::size_t>(e);
  }
};

struct DevVector {
  const float* p{nullptr};
};

struct DevHc {
  DevTensor fn;
  DevVector base;
  DevVector scale;
};

/// `wqkv` stacks the q, k and v projection rows ([3 * inner][hidden]);
/// `w_fbr` stacks ssm_f_a, ssm_beta and ssm_rda ([rank + 2 * heads][hidden]).
struct DevRda {
  DevTensor wqkv, conv_q, conv_k, conv_v, w_fbr, w_f_b, w_g, wo;
  /// The prompt pass's Q8_0 copies of the decay-gate stack and w_f_b (null
  /// unless SUPERROC_RAON1_PF_F32Q8=1). The decode side never reads them.
  DevTensor w_fbr_q8, w_f_b_q8;
  DevVector a, dt_bias, o_norm;
};

struct DevMla {
  DevTensor wq_a, wq_b, wkv_a_mqa, wk_b, wv_b, wqkv_gate, wo;
  /// Loader-stacked wq_a rows then wkv_a_mqa rows (same type and K
  /// required; null without SUPERROC_RAON1_PF_DENSE_MERGE=1 or when the pair
  /// does not stack). The merged prompt pass runs one grouped GEMM over it.
  DevTensor wqa_kva;
  DevVector q_a_norm, kv_a_norm;
  /// The decode absorb matvecs' row-transposed copies
  /// (wk_bT[h][i][r] = wk_b[h][r][i], wv_bT[h][j][r] = wv_b[h][r][j]),
  /// built at load only when the absorb switch is on. Stored BF16 when every
  /// value is BF16-exact and F32 otherwise (type is kBF16 / kF32; either
  /// reads back the exact source value).
  DevTensor wk_b_abs, wv_b_abs;
};

/// `gate_up` stacks the gate rows and the up rows ([2 * ff][hidden]).
struct DevFfn {
  DevTensor gate_up;
  DevTensor down;
};

struct DevMoe {
  DevTensor gate_inp;
  /// [expert][2 * expert_ff][hidden]: expert e's gate rows, then its up rows.
  DevTensor gate_up_exps;
  DevTensor down_exps;
  DevVector probs_bias;
  DevFfn shared;
};

struct DevLayer {
  bool mla{false};
  DevVector attn_norm, ffn_norm;
  DevHc hc_attn, hc_ffn;
  DevRda rda;
  DevMla mla_w;
  DevFfn dense;
  DevMoe moe;
};

/// Every device allocation the model makes, freed together (a failed load
/// must not leak the tensors it already uploaded).
struct Allocs {
  std::vector<void*> owned;
  std::size_t bytes{0};
  void* Add(std::size_t bytes_in) {
    void* p = DevAlloc(bytes_in);
    if (p != nullptr) {
      owned.push_back(p);
      bytes += bytes_in;
    }
    return p;
  }
  ~Allocs() {
    for (void* p : owned) {
      (void)hipFree(p);
    }
  }
};

/// True for the storage types the shared GEMV decodes in place: F32, Q8_0
/// (gemv_quant.hip) and the K-quants Q4_K / Q6_K (quant_ops.hpp's sub16
/// route, the same decoder the expert kernels below use).
constexpr bool IsGemvType(GgmlType t) {
  return t == GgmlType::kF32 || t == GgmlType::kBF16 || t == GgmlType::kQ8_0 ||
         t == GgmlType::kQ4_K || t == GgmlType::kQ6_K;
}

/// Uploads one tensor: Q8_0, Q4_K, Q6_K, Q5_0 and F32 in their stored form,
/// BF16 converted to F32 (lossless). Anything else fails the load.
bool UpTensor(const TensorRef& t, DevTensor* out, Allocs* al,
              std::string* err) {
  if (t.empty()) {
    *err = "raon1: empty tensor " + std::string(t.name);
    return false;
  }
  if (t.type == GgmlType::kF32 || t.type == GgmlType::kQ8_0 ||
      t.type == GgmlType::kQ4_K || t.type == GgmlType::kQ6_K ||
      t.type == GgmlType::kQ5_0) {
    const std::size_t n = static_cast<std::size_t>(t.SizeBytes());
    void* p = al->Add(n);
    if (p == nullptr || !DevCopy(p, t.data, n)) {
      *err = HipError("raon1: uploading a weight tensor");
      return false;
    }
    *out = DevTensor{p,      t.type,    t.rows,
                     t.cols, t.experts, static_cast<std::size_t>(t.RowBytes())};
    return true;
  }
  if (t.type == GgmlType::kBF16) {
    const std::size_t elems = static_cast<std::size_t>(t.ElementCount());
    std::vector<float> host(elems);
    Bf16ToF32(t.data, host.data(), elems);
    const std::size_t n = elems * sizeof(float);
    void* p = al->Add(n);
    if (p == nullptr || !DevCopy(p, host.data(), n)) {
      *err = HipError("raon1: uploading a converted BF16 tensor");
      return false;
    }
    *out =
        DevTensor{p,         GgmlType::kF32,
                  t.rows,    t.cols,
                  t.experts, static_cast<std::size_t>(t.cols) * sizeof(float)};
    return true;
  }
  *err = "raon1: tensor " + std::string(t.name) +
         " has a storage type the GPU path does not load";
  return false;
}

/// Uploads `parts` -- one storage type, one column count, one expert count --
/// as a single stack whose rows are the parts' rows one after another; with
/// experts, expert e's block holds every part's rows of e before expert e +
/// 1's. BF16 parts are widened to F32 like UpTensor does.
bool UpStacked(std::initializer_list<TensorRef> parts, DevTensor* out,
               Allocs* al, std::string* err) {
  if (parts.size() == 0) {
    *err = "raon1: empty weight stack";
    return false;
  }
  const TensorRef& first = *parts.begin();
  std::uint64_t rows = 0;
  for (const TensorRef& t : parts) {
    if (t.empty()) {
      *err = "raon1: empty tensor " + std::string(t.name);
      return false;
    }
    if (t.type != first.type || t.cols != first.cols ||
        t.experts != first.experts) {
      *err = "raon1: tensor " + std::string(t.name) +
             " does not match the stack of " + std::string(first.name);
      return false;
    }
    rows += t.rows;
  }
  const bool bf16 = first.type == GgmlType::kBF16;
  const bool packed =
      first.type == GgmlType::kF32 || first.type == GgmlType::kQ8_0 ||
      first.type == GgmlType::kQ4_K || first.type == GgmlType::kQ6_K ||
      first.type == GgmlType::kQ5_0;
  if (!bf16 && !packed) {
    *err = "raon1: tensor " + std::string(first.name) +
           " has a storage type the GPU path does not load";
    return false;
  }
  const std::size_t row_bytes =
      bf16 ? static_cast<std::size_t>(first.cols) * sizeof(float)
           : static_cast<std::size_t>(first.RowBytes());
  const std::size_t total = static_cast<std::size_t>(rows) *
                            static_cast<std::size_t>(first.experts) * row_bytes;
  void* p = al->Add(total);
  if (p == nullptr) {
    *err = HipError("raon1: uploading a weight stack");
    return false;
  }
  auto* dst = static_cast<std::uint8_t*>(p);
  bool ok = true;
  if (bf16) {
    // The parts share a width but not a row count (the decay-gate stack is
    // ssm_f_a [rank] then ssm_beta / ssm_rda [heads]); every part converts
    // and copies exactly its own rows.
    std::size_t max_elems = 0;
    for (const TensorRef& t : parts) {
      max_elems = std::max(max_elems, static_cast<std::size_t>(first.cols) *
                                          static_cast<std::size_t>(t.rows));
    }
    std::vector<float> host(max_elems);
    for (std::uint64_t e = 0; e < first.experts && ok; ++e) {
      for (const TensorRef& t : parts) {
        const std::size_t elems = static_cast<std::size_t>(first.cols) *
                                  static_cast<std::size_t>(t.rows);
        Bf16ToF32(t.Expert(e), host.data(), elems);
        ok = DevCopy(dst, host.data(), elems * sizeof(float));
        dst += elems * sizeof(float);
      }
    }
  } else {
    for (std::uint64_t e = 0; e < first.experts && ok; ++e) {
      for (const TensorRef& t : parts) {
        const std::size_t n = static_cast<std::size_t>(t.rows) *
                              static_cast<std::size_t>(t.RowBytes());
        ok = DevCopy(dst, t.Expert(e), n);
        dst += n;
      }
    }
  }
  if (!ok) {
    *err = HipError("raon1: uploading a weight stack");
    return false;
  }
  *out = DevTensor{p,
                   bf16 ? GgmlType::kF32 : first.type,
                   rows,
                   first.cols,
                   first.experts,
                   row_bytes};
  return true;
}

/// Q8_0 block (34 bytes): fp16 scale + 32 int8 values, the storage layout
/// qwen's batched quant GEMMs read. Host only.
struct HostQ8_0Block {
  std::uint16_t d;
  std::int8_t qs[32];
};

std::uint16_t FloatToFp16Bits(float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
  const int exp = static_cast<int>((bits >> 23) & 0xffu) - 112;
  const std::uint32_t mant = bits & 0x7fffffu;
  if (exp >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7bffu);
  }
  if (exp <= 0) {
    if (exp < -10) {
      return sign;
    }
    const std::uint32_t shifted = (mant | 0x800000u) >> (1 - exp);
    return static_cast<std::uint16_t>(sign | (shifted >> 13));
  }
  return static_cast<std::uint16_t>(sign | (exp << 10) | (mant >> 13));
}

/// One Q8_0 row over `cols` (multiple of 32) F32 values: per-32 amax scale,
/// round-half-away.
void QuantizeQ8_0Row(const float* src, HostQ8_0Block* dst, std::size_t cols) {
  for (std::size_t b = 0; b < cols / 32; ++b) {
    float amax = 0.0F;
    for (int i = 0; i < 32; ++i) {
      const float v =
          src[b * 32 + i] >= 0.0F ? src[b * 32 + i] : -src[b * 32 + i];
      if (v > amax) {
        amax = v;
      }
    }
    const float d = amax / 127.0F;
    const float id = d != 0.0F ? 1.0F / d : 0.0F;
    dst[b].d = FloatToFp16Bits(d);
    for (int i = 0; i < 32; ++i) {
      const float v = src[b * 32 + i] * id;
      const float q = v >= 0.0F ? v + 0.5F : v - 0.5F;
      const int qi = static_cast<int>(q);
      dst[b].qs[i] = static_cast<std::int8_t>(qi < -128  ? -128
                                              : qi > 127 ? 127
                                                         : qi);
    }
  }
}

/// SUPERROC_RAON1_PF_F32Q8=1 (read once): the loader keeps a second Q8_0
/// copy of the F32-born decay-gate projections (w_fbr, w_f_b) for the
/// prompt pass, which runs them through the grouped quant GEMM instead of
/// the F32 tile kernels. The decode side (step, verify, commit) always
/// reads the exact copies, so its arithmetic does not change.
/// Unset: today's F32 load and F32 kernels exactly everywhere.
int PrefillF32Q8() {
  static const int mode = [] {
    const char* env = std::getenv("SUPERROC_RAON1_PF_F32Q8");
    return (env != nullptr && env[0] == '1') ? 1 : 0;
  }();
  return mode;
}

/// SUPERROC_RAON1_PF_DENSE_MERGE=1 (read once): the prompt pass's MLA
/// wq_a + wkv_a_mqa (same input rows, same type, same K) run as one
/// grouped GEMM over the loader-stacked rows instead of two launches, then
/// split into q_a / kv. Unset: two launches exactly as today.
bool PrefillDenseMerge() {
  static const bool on = [] {
    const char* env = std::getenv("SUPERROC_RAON1_PF_DENSE_MERGE");
    return env != nullptr && env[0] == '1';
  }();
  return on;
}

/// UpTensor for a single BF16 tensor stored as Q8_0 (widened exactly like
/// UpTensor, then quantized per row). Only the decay-gate w_f_b uses this.
bool UpTensorQ8(const TensorRef& t, DevTensor* out, Allocs* al,
                std::string* err) {
  if (t.empty()) {
    *err = "raon1: empty tensor " + std::string(t.name);
    return false;
  }
  if (t.type != GgmlType::kBF16 || t.cols % 32 != 0) {
    *err = "raon1: tensor " + std::string(t.name) +
           " is not a 32-wide BF16 tensor for the Q8 load";
    return false;
  }
  const std::size_t cols = static_cast<std::size_t>(t.cols);
  const std::size_t rows = static_cast<std::size_t>(t.rows);
  const std::size_t experts = static_cast<std::size_t>(t.experts);
  const std::size_t row_bytes = cols / 32 * sizeof(HostQ8_0Block);
  std::vector<float> wide(cols);
  std::vector<HostQ8_0Block> qrow(cols / 32);
  const std::size_t total = rows * experts * row_bytes;
  void* p = al->Add(total);
  if (p == nullptr) {
    *err = HipError("raon1: uploading a Q8 weight tensor");
    return false;
  }
  auto* dst = static_cast<std::uint8_t*>(p);
  bool ok = true;
  for (std::uint64_t e = 0; e < experts && ok; ++e) {
    for (std::uint64_t r = 0; r < rows && ok; ++r) {
      Bf16ToF32(t.Expert(e) + r * cols * 2, wide.data(), cols);
      QuantizeQ8_0Row(wide.data(), qrow.data(), cols);
      ok = DevCopy(dst, qrow.data(), row_bytes);
      dst += row_bytes;
    }
  }
  if (!ok) {
    *err = HipError("raon1: uploading a Q8 weight tensor");
    return false;
  }
  *out = DevTensor{p, GgmlType::kQ8_0, rows, cols, experts, row_bytes};
  return true;
}

/// UpStacked for BF16 parts stored as one Q8_0 stack (same row order as
/// UpStacked; every part widens then quantizes exactly its own rows).
bool UpStackedQ8(std::initializer_list<TensorRef> parts, DevTensor* out,
                 Allocs* al, std::string* err) {
  if (parts.size() == 0) {
    *err = "raon1: empty weight stack";
    return false;
  }
  const TensorRef& first = *parts.begin();
  for (const TensorRef& t : parts) {
    if (t.empty()) {
      *err = "raon1: empty tensor in the Q8 stack";
      return false;
    }
    if (t.type != GgmlType::kBF16 || t.cols != first.cols ||
        t.experts != first.experts) {
      *err = "raon1: tensor " + std::string(t.name) +
             " does not match the Q8 stack";
      return false;
    }
  }
  if (first.cols % 32 != 0) {
    *err = "raon1: Q8 stack width is not a multiple of 32";
    return false;
  }
  const std::size_t cols = static_cast<std::size_t>(first.cols);
  const std::size_t blocks = cols / 32;
  const std::size_t row_bytes = blocks * sizeof(HostQ8_0Block);
  std::uint64_t rows = 0;
  std::size_t max_elems = 0;
  for (const TensorRef& t : parts) {
    rows += t.rows;
    const std::size_t elems = cols * static_cast<std::size_t>(t.rows);
    if (elems > max_elems) {
      max_elems = elems;
    }
  }
  std::vector<float> wide(max_elems);
  std::vector<HostQ8_0Block> qrow(blocks);
  const std::size_t total =
      rows * static_cast<std::size_t>(first.experts) * row_bytes;
  void* p = al->Add(total);
  if (p == nullptr) {
    *err = HipError("raon1: uploading a Q8 weight stack");
    return false;
  }
  auto* dst = static_cast<std::uint8_t*>(p);
  bool ok = true;
  for (std::uint64_t e = 0; e < first.experts && ok; ++e) {
    for (const TensorRef& t : parts) {
      const std::size_t nrows = static_cast<std::size_t>(t.rows);
      for (std::uint64_t r = 0; r < nrows && ok; ++r) {
        Bf16ToF32(t.Expert(e) + r * cols * 2, wide.data(), cols);
        QuantizeQ8_0Row(wide.data(), qrow.data(), cols);
        ok = DevCopy(dst, qrow.data(), row_bytes);
        dst += row_bytes;
      }
    }
  }
  if (!ok) {
    *err = HipError("raon1: uploading a Q8 weight stack");
    return false;
  }
  *out = DevTensor{p,
                   GgmlType::kQ8_0,
                   rows,
                   cols,
                   static_cast<std::uint64_t>(first.experts),
                   row_bytes};
  return true;
}

/// The F32 values of an MLA absorb matrix exactly as the MLA kernels read
/// them (BF16 widened, Q8_0 / Q6_K dequantized with the core decoders the CPU
/// reference uses, row by row). Host only; the upload is UpMlaMatrixF32's.
bool MlaMatrixHost(const TensorRef& t, std::vector<float>* host,
                   std::string* err) {
  if (t.empty()) {
    *err = "raon1: empty tensor " + std::string(t.name);
    return false;
  }
  const std::size_t elems = static_cast<std::size_t>(t.ElementCount());
  host->assign(elems, 0.0F);
  if (t.type == GgmlType::kF32) {
    std::memcpy(host->data(), t.data, elems * sizeof(float));
    return true;
  }
  if (t.type == GgmlType::kBF16) {
    Bf16ToF32(t.data, host->data(), elems);
    return true;
  }
  if (t.type != GgmlType::kQ8_0 && t.type != GgmlType::kQ6_K) {
    *err = "raon1: tensor " + std::string(t.name) +
           " is not a storage type the MLA kernels read (F32, BF16, Q8_0, "
           "Q6_K)";
    return false;
  }
  const std::size_t k = static_cast<std::size_t>(t.cols);
  const std::size_t rows =
      static_cast<std::size_t>(t.rows) * static_cast<std::size_t>(t.experts);
  const std::size_t row_bytes = t.RowBytes();
  const auto* src = static_cast<const std::uint8_t*>(t.data);
  for (std::size_t r = 0; r < rows; ++r) {
    float* dst = host->data() + r * k;
    if (t.type == GgmlType::kQ8_0) {
      quant::DequantizeQ8_0(src + r * row_bytes, dst, k);
    } else {
      quant::DequantizeQ6_K(src + r * row_bytes, dst, k);
    }
  }
  return true;
}

/// The MLA absorbed-attention kernels read wk_b / wv_b as F32, so a quantized
/// copy (Q8_0 / Q6_K on the Q4_K_M artifact) is dequantized on the host at
/// load with the core decoders the CPU reference uses, row by row; every
/// decoded value is exactly the one reference.cpp dots against.
bool UpMlaMatrixF32(const TensorRef& t, DevTensor* out, Allocs* al,
                    std::string* err) {
  std::vector<float> host;
  if (!MlaMatrixHost(t, &host, err)) {
    return false;
  }
  const std::size_t n = host.size();
  void* p = al->Add(n * sizeof(float));
  if (p == nullptr || !DevCopy(p, host.data(), n * sizeof(float))) {
    *err = HipError("raon1: uploading a dequantized MLA matrix");
    return false;
  }
  *out = DevTensor{p,         GgmlType::kF32,
                   t.rows,    t.cols,
                   t.experts, static_cast<std::size_t>(t.cols) * sizeof(float)};
  return true;
}

/// The decode absorb kernel's row-transposed copy of one absorb matrix:
///   dst[h][i][r] = src[h][r][i]   (src is [heads][rows][cols], cols of a
///   row contiguous in the file: wk_b is [kv][nope], wv_b is [dv][kv], so
///   the copies come out [nope][kv] and [kv][dv], the kernels' layouts)
/// built from MlaMatrixHost's values. Stored BF16 when every value is
/// BF16-exact (the low 16 bits of its F32 image are zero, so the BF16 lift is
/// the same value) and F32 otherwise; the kernel reads either through the
/// same arithmetic, so no value changes. `err` is set and false returned if
/// the tensor is not [heads][rows][cols].
bool UpAbsorbTranspose(const TensorRef& t, std::uint64_t rows,
                       std::uint64_t cols, DevTensor* out, Allocs* al,
                       std::string* err) {
  if (t.experts == 0 || t.rows != rows || t.cols != cols) {
    *err = "raon1: tensor " + std::string(t.name) + " has shape " +
           std::to_string(t.cols) + "x" + std::to_string(t.rows) + "x" +
           std::to_string(t.experts) + ", the absorb copy needs " +
           std::to_string(cols) + "x" + std::to_string(rows) + "x experts";
    return false;
  }
  std::vector<float> host;
  if (!MlaMatrixHost(t, &host, err)) {
    return false;
  }
  const std::size_t heads = static_cast<std::size_t>(t.experts);
  const std::size_t r = static_cast<std::size_t>(rows);
  const std::size_t c = static_cast<std::size_t>(cols);
  const std::size_t elems = heads * r * c;
  bool bf16 = true;
  for (std::size_t i = 0; i < elems && bf16; ++i) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &host[i], sizeof(bits));
    bf16 = (bits & 0xFFFFU) == 0;
  }
  const std::size_t unit = bf16 ? sizeof(std::uint16_t) : sizeof(float);
  void* p = al->Add(elems * unit);
  if (p == nullptr) {
    *err = HipError("raon1: allocating an absorb copy");
    return false;
  }
  if (bf16) {
    std::vector<std::uint16_t> conv(elems);
    for (std::size_t h = 0; h < heads; ++h) {
      for (std::size_t row = 0; row < r; ++row) {
        const std::size_t src = (h * r + row) * c;
        for (std::size_t i = 0; i < c; ++i) {
          std::uint32_t bits = 0;
          std::memcpy(&bits, &host[src + i], sizeof(bits));
          conv[(h * c + i) * r + row] = static_cast<std::uint16_t>(bits >> 16);
        }
      }
    }
    if (!DevCopy(p, conv.data(), elems * sizeof(std::uint16_t))) {
      *err = HipError("raon1: uploading a BF16 absorb copy");
      return false;
    }
  } else {
    std::vector<float> conv(elems);
    for (std::size_t h = 0; h < heads; ++h) {
      for (std::size_t row = 0; row < r; ++row) {
        const std::size_t src = (h * r + row) * c;
        for (std::size_t i = 0; i < c; ++i) {
          conv[(h * c + i) * r + row] = host[src + i];
        }
      }
    }
    if (!DevCopy(p, conv.data(), elems * sizeof(float))) {
      *err = HipError("raon1: uploading an F32 absorb copy");
      return false;
    }
  }
  // The copy is transposed: `cols` rows of `rows` values per head.
  *out = DevTensor{p,         bf16 ? GgmlType::kBF16 : GgmlType::kF32,
                   cols,      rows,
                   t.experts, r * unit};
  return true;
}

bool UpVector(const VectorRef& v, DevVector* out, Allocs* al,
              std::string* err) {
  if (v.tensor.type != GgmlType::kF32 && v.tensor.type != GgmlType::kBF16) {
    *err = "raon1: vector " + std::string(v.tensor.name) +
           " is not a dense float type";
    return false;
  }
  const std::size_t elems = static_cast<std::size_t>(v.tensor.ElementCount());
  std::vector<float> host(elems);
  if (v.tensor.type == GgmlType::kBF16) {
    Bf16ToF32(v.tensor.data, host.data(), elems);
  } else {
    std::memcpy(host.data(), v.tensor.data, elems * sizeof(float));
  }
  void* p = al->Add(elems * sizeof(float));
  if (p == nullptr || !DevCopy(p, host.data(), elems * sizeof(float))) {
    *err = HipError("raon1: uploading a vector");
    return false;
  }
  *out = DevVector{static_cast<const float*>(p)};
  return true;
}

// ---------------------------------------------------------------------------
// Per-sequence device state.
// ---------------------------------------------------------------------------
struct DevState;

/// Scratch of the batched prompt pass, one set of chunk-capacity buffers per
/// session, created by the first batched chunk.
struct BatchBufs {
  std::vector<void*> owned;
  std::size_t bytes{0};
  bool ok{true};
  /// Prompt-pass chunk length this scratch was sized for.
  std::uint32_t chunk_tokens{0};

  int* tokid{nullptr};
  int* ids{nullptr};
  float* router_w{nullptr};
  /// The GEMM-scores router (SUPERROC_RAON1_PF_ROUTER_BATCH=2): one row of
  /// expert dots per token of the chunk. Sized for the chunk cap times the
  /// expert count.
  float* router_scores{nullptr};
  int* offsets{nullptr};
  int* slot_pos{nullptr};
  int* slot_tok{nullptr};

  /// The grouped Q8_0 MoE path (SUPERROC_RAON1_PF_MOE_GRP=1): the compact-slot
  /// weights and the group-local slot -> tile map ling3_moe_group_batch
  /// writes, the group arrays that kernel and the grouped GEMM read, and the
  /// two tiled Q8_1 activation buffers. Allocated by the first chunk that
  /// takes the path; the default path allocates nothing here.
  float* moe_slot_w{nullptr};
  int* moe_slot_dest{nullptr};
  int* grp_e{nullptr};
  int* grp_off{nullptr};
  int* grp_cnt{nullptr};
  int* grp_zp{nullptr};
  int grp_capacity{0};
  int grp_tiles_cap{0};
  void* q8_act_gu{nullptr};
  void* q8_act_down{nullptr};
  /// The grouped route's output under SUPERROC_RAON1_MOE_DUMP_SHADOW=1 (one
  /// chunk of hidden-size rows); nullptr unless that diagnostic ran.
  float* moe_shadow{nullptr};
  /// The dense grouped route (SUPERROC_RAON1_PF_DENSE_GRP=1): one tiled Q8_1
  /// activation buffer sized for the widest dense input (the 5120-wide
  /// delta-rule output and attention maps) and the single-group arrays
  /// (expert, offset, count, 2-entry tile prefix). Allocated by the first
  /// chunk that takes the route; the default path allocates nothing here.
  /// The staged tiles are keyed on the input they hold (pointer, rows,
  /// columns): consecutive projections that read the same rows (the
  /// delta-rule wqkv and w_g both read the attention-normed residual) share
  /// one quantisation; any other input quantises afresh. A buffer that a
  /// site reads is rewritten in place (the residual at its norms), the key
  /// must be cleared there: DenseQ8Reset.
  void* dense_q8{nullptr};
  int* dense_grp{nullptr};
  const float* dense_q8_src{nullptr};
  int dense_q8_n{0};
  int dense_q8_k{0};
  /// The =2 route's block Q8_1 activation buffer (widest grouped input at
  /// the chunk cap), keyed on the input it holds like dense_q8.
  void* dense_q8b{nullptr};
  const float* dense_q8b_src{nullptr};
  int dense_q8b_n{0};
  int dense_q8b_k{0};

  /// Drops the staged-tile key: call whenever a buffer a grouped site reads
  /// is rewritten in place (the pointer stays, the rows change).
  void DenseQ8Reset() {
    dense_q8_src = nullptr;
    dense_q8b_src = nullptr;
  }

  /// The DENSE_MERGE prompt pass's stacked MLA output ([cap][r1 + r2]),
  /// split into q_a / kv after the merged GEMM. Allocated by the first
  /// chunk that takes the merged route; the default path allocates
  /// nothing here.
  float* qa_kv{nullptr};
  bool EnsureQaKv(std::size_t rows) {
    if (qa_kv != nullptr) {
      return true;
    }
    (void)hipDeviceSynchronize();
    qa_kv = F(rows);
    return ok && qa_kv != nullptr;
  }

  float* emb{nullptr};
  float* streams_a{nullptr};
  float* streams_b{nullptr};
  float* cur{nullptr};
  float* tail{nullptr};
  float* branch{nullptr};
  float* mixes_in{nullptr};
  float* mixes{nullptr};
  float* pre{nullptr};
  float* post{nullptr};
  float* comb{nullptr};

  float* proj{nullptr};
  float* q{nullptr};
  float* k{nullptr};
  float* v{nullptr};
  float* fbr{nullptr};
  // The f_a / beta / rda parts of a chunk, split out of the merged rows:
  // the low-rank f gemm and the per-token decay kernels read dense rows.
  float* fa{nullptr};
  float* beta_raw{nullptr};
  float* delta{nullptr};
  float* f{nullptr};
  float* g1{nullptr};
  float* beta_sig{nullptr};
  float* g2{nullptr};
  float* o{nullptr};
  float* o_gated{nullptr};

  float* q_a{nullptr};
  float* q_all{nullptr};
  float* kv{nullptr};
  float* attn_out{nullptr};
  float* mla_gate{nullptr};
  float* gate100{nullptr};

  float* gu{nullptr};
  float* mid{nullptr};
  float* down_out{nullptr};
  float* xg{nullptr};
  float* gu_e{nullptr};
  float* mid_e{nullptr};
  float* yd{nullptr};

  /// Attention score scratch (tok batch * heads * n_pos floats), grow-only.
  float* scores{nullptr};
  std::size_t scores_floats{0};
  /// The small-m path's split-K attention scratch: q_abs
  /// [kMlaSplitkRows][heads][kv] and the partials
  /// [kMlaSplitkRows][heads][slices] (+ kv accumulators), allocated by the
  /// first chunk that takes the path.
  float* mla_q_abs{nullptr};
  float* mla_part_m{nullptr};
  float* mla_part_l{nullptr};
  float* mla_part_acc{nullptr};
  /// The absorb arm's combined latent [rows][heads][kv] and 1/sum
  /// [rows][heads] (allocated with the small-m scratch).
  float* mla_abs_lat{nullptr};
  float* mla_abs_inv{nullptr};
  /// The all-rows head: kMlaTokBatch normed rows and their logits.
  float* norm_rows{nullptr};
  float* logits_rows{nullptr};

  /// The WMMA prefill attention's f16 staging (kernels/ling3_mla_w2.hpp),
  /// allocated by the first prompt pass that takes SUPERROC_RAON1_MLA_W2=1
  /// or SUPERROC_RAON1_MLA_FW=1 (the fused path reuses k16/vt) and sized to
  /// the cache's position cap (which only grows).
  ling3::MlaW2Bufs w2{};
  std::size_t w2_bytes{0};

  /// The fused WMMA flash path's own staging (kernels/ling3_mla_fw.hpp),
  /// allocated by the first prompt pass that takes SUPERROC_RAON1_MLA_FW=1:
  /// q16 [rows][kv_a], o [rows][kv], rowsum [rows], qt [n_head][chunk][nope].
  ling3::MlaFwBufs fw{};
  std::size_t fw_bytes{0};

  float* F(std::size_t n) {
    void* p = DevAlloc(n * sizeof(float));
    if (p == nullptr) {
      ok = false;
      return nullptr;
    }
    owned.push_back(p);
    bytes += n * sizeof(float);
    return static_cast<float*>(p);
  }

  void* Raw(std::size_t n) {
    void* p = DevAlloc(n);
    if (p == nullptr) {
      ok = false;
      return nullptr;
    }
    owned.push_back(p);
    bytes += n;
    return p;
  }

  /// Grows the score scratch to at least `n` floats (freed and reallocated
  /// when it is short; the stream must be idle).
  bool EnsureScores(std::size_t n) {
    if (scores != nullptr && scores_floats >= n) {
      return true;
    }
    if (scores != nullptr) {
      (void)hipDeviceSynchronize();
      owned.erase(std::find(owned.begin(), owned.end(), scores));
      bytes -= scores_floats * sizeof(float);
      (void)hipFree(scores);
      scores = nullptr;
    }
    scores = F(n);
    scores_floats = scores != nullptr ? n : 0;
    return scores != nullptr;
  }

  /// Allocates the grouped Q8_0 MoE scratch once (SUPERROC_RAON1_PF_MOE_GRP=1).
  /// `slots` is the chunk cap times the routed count; the group arrays hold
  /// the worst case n_expert + slots/group_cap + 1 groups (grp_zp one longer),
  /// and the Q8_1 buffers hold the worst-case tile count (groups + slots/16)
  /// times each GEMM's K-blocks at LING3_WMMA_ACT_TILE_BYTES per tile. The
  /// stream must be idle; only the grouped branch calls this, so the default
  /// path allocates nothing here.
  bool EnsureMoeGroup(int n_expert, int slots, int k_gu, int k_down) {
    if (q8_act_gu != nullptr) {
      return true;
    }
    grp_capacity = n_expert + slots / kMoeGroupCap + 2;
    grp_tiles_cap = slots / 16 + grp_capacity;
    const std::size_t capz = static_cast<std::size_t>(grp_capacity);
    moe_slot_w = F(static_cast<std::size_t>(slots));
    moe_slot_dest =
        static_cast<int*>(Raw(static_cast<std::size_t>(slots) * sizeof(int)));
    grp_e = static_cast<int*>(Raw(capz * sizeof(int)));
    grp_off = static_cast<int*>(Raw(capz * sizeof(int)));
    grp_cnt = static_cast<int*>(Raw(capz * sizeof(int)));
    grp_zp = static_cast<int*>(Raw((capz + 1) * sizeof(int)));
    q8_act_gu =
        Raw(static_cast<std::size_t>(grp_tiles_cap) *
            static_cast<std::size_t>(k_gu / 32) * LING3_WMMA_ACT_TILE_BYTES);
    q8_act_down =
        Raw(static_cast<std::size_t>(grp_tiles_cap) *
            static_cast<std::size_t>(k_down / 32) * LING3_WMMA_ACT_TILE_BYTES);
    return ok && moe_slot_w != nullptr && moe_slot_dest != nullptr &&
           grp_e != nullptr && grp_off != nullptr && grp_cnt != nullptr &&
           grp_zp != nullptr && q8_act_gu != nullptr && q8_act_down != nullptr;
  }

  /// Allocates the dense grouped route's scratch once
  /// (SUPERROC_RAON1_PF_DENSE_GRP=1): the Q8_1 buffer for the widest grouped
  /// input (the block-0 dense down's 12032 columns) at the chunk cap and the
  /// single-group arrays (expert, offset, count, 2-entry tile prefix). The
  /// stream must be idle; only the grouped branch calls this, so the default
  /// path allocates nothing here.
  bool EnsureDenseGroup(int cap) {
    if (dense_q8 != nullptr) {
      return true;
    }
    (void)hipDeviceSynchronize();
    const int tiles = (cap + 15) / 16;
    dense_q8 = Raw(static_cast<std::size_t>(tiles) *
                   static_cast<std::size_t>(kDenseGroupKMax / 32) *
                   LING3_WMMA_ACT_TILE_BYTES);
    dense_grp = static_cast<int*>(Raw(5 * sizeof(int)));
    dense_q8b = Raw(qh::QuantizedActivationBytes(static_cast<std::size_t>(cap),
                                                 kDenseGroupKMax));
    return ok && dense_q8 != nullptr && dense_grp != nullptr &&
           dense_q8b != nullptr;
  }

  /// Grows the WMMA prefill attention staging (kernels/ling3_mla_w2.hpp) to a
  /// cache position cap, rounded up to its 64-position tile. All six buffers
  /// are reallocated together because k16/vt/p16 are indexed by cap; the
  /// stream must be idle. Only the SUPERROC_RAON1_MLA_W2=1 prompt pass calls
  /// this, so the default path allocates nothing here.
  bool EnsureMlaW2(int cap, int kv_a, int kv) {
    cap = (cap + 63) & ~63;
    if (w2.cap >= cap) {
      return true;
    }
    if (w2_bytes != 0) {
      (void)hipDeviceSynchronize();
      for (void* p :
           {static_cast<void*>(w2.k16), static_cast<void*>(w2.vt),
            static_cast<void*>(w2.q16), static_cast<void*>(w2.p16),
            static_cast<void*>(w2.o), static_cast<void*>(w2.rowsum)}) {
        if (p == nullptr) {
          continue;
        }
        const auto it = std::find(owned.begin(), owned.end(), p);
        if (it != owned.end()) {
          owned.erase(it);
        }
        (void)hipFree(p);
      }
      bytes -= w2_bytes;
      w2_bytes = 0;
    }
    w2 = ling3::MlaW2Bufs{};
    const std::size_t rows = static_cast<std::size_t>(ling3::kMlaW2Rows);
    const std::size_t capz = static_cast<std::size_t>(cap);
    const std::size_t kaz = static_cast<std::size_t>(kv_a);
    const std::size_t kvz = static_cast<std::size_t>(kv);
    const std::size_t before = bytes;
    w2.k16 = static_cast<__half*>(Raw(capz * kaz * sizeof(__half)));
    w2.vt = static_cast<__half*>(Raw(kvz * capz * sizeof(__half)));
    w2.q16 = static_cast<__half*>(Raw(rows * kaz * sizeof(__half)));
    w2.p16 = static_cast<__half*>(Raw(rows * capz * sizeof(__half)));
    w2.o = F(rows * kvz);
    w2.rowsum = F(rows);
    w2.cap = cap;
    w2_bytes = bytes - before;
    return w2.k16 != nullptr && w2.vt != nullptr && w2.q16 != nullptr &&
           w2.p16 != nullptr && w2.o != nullptr && w2.rowsum != nullptr;
  }

  /// Grows the fused flash attention's staging (kernels/ling3_mla_fw.hpp) to
  /// `rows` query rows (chunk_tokens * n_head) and `chunk` tokens per chunk.
  /// The stream must be idle; only SUPERROC_RAON1_MLA_FW=1 calls this, so the
  /// default path allocates nothing here.
  bool EnsureMlaFw(std::size_t rows, std::size_t chunk, int kv_a, int kv,
                   int n_head, int nope) {
    if (fw.rows_cap >= static_cast<int>(rows) && fw.qt != nullptr) {
      return true;
    }
    if (fw_bytes != 0) {
      (void)hipDeviceSynchronize();
      for (void* p :
           {static_cast<void*>(fw.q16), static_cast<void*>(fw.o),
            static_cast<void*>(fw.rowsum), static_cast<void*>(fw.qt)}) {
        if (p == nullptr) {
          continue;
        }
        const auto it = std::find(owned.begin(), owned.end(), p);
        if (it != owned.end()) {
          owned.erase(it);
        }
        (void)hipFree(p);
      }
      bytes -= fw_bytes;
      fw_bytes = 0;
    }
    fw = ling3::MlaFwBufs{};
    const std::size_t kaz = static_cast<std::size_t>(kv_a);
    const std::size_t kvz = static_cast<std::size_t>(kv);
    const std::size_t qt = static_cast<std::size_t>(n_head) * chunk *
                           static_cast<std::size_t>(nope);
    const std::size_t before = bytes;
    fw.q16 = static_cast<__half*>(Raw(rows * kaz * sizeof(__half)));
    fw.o = F(rows * kvz);
    fw.rowsum = F(rows);
    fw.qt = F(qt);
    fw.rows_cap = static_cast<int>(rows);
    fw_bytes = bytes - before;
    return fw.q16 != nullptr && fw.o != nullptr && fw.rowsum != nullptr &&
           fw.qt != nullptr;
  }

  ~BatchBufs() {
    for (void* p : owned) {
      (void)hipFree(p);
    }
  }
};

struct DevState {
  std::uint32_t max_ctx{0};
  std::uint32_t pos{0};
  std::size_t bytes{0};
  std::vector<void*> owned;

  /// [block] conv history + delta state (RDA blocks only).
  std::vector<float*> conv;
  std::vector<float*> ssm;
  /// [block] F32 latent cache rows (MLA blocks only).
  std::vector<float*> mla_cache;

  float* emb{nullptr};
  float* streams_a{nullptr};
  float* streams_b{nullptr};
  float* cur{nullptr};
  float* tail{nullptr};
  float* branch{nullptr};
  float* mixes_in{nullptr};
  float* mixes{nullptr};
  float* pre{nullptr};
  float* post{nullptr};
  float* comb{nullptr};

  /// [3 * inner]: the q | k | v projection output.
  float* proj{nullptr};
  float* q{nullptr};
  float* k{nullptr};
  float* v{nullptr};
  /// [rank + 2 * heads]: ssm_f_a | ssm_beta | ssm_rda; f_a, beta_raw and
  /// delta are its three segments.
  float* fbr{nullptr};
  float* f_a{nullptr};
  float* beta_raw{nullptr};
  float* delta{nullptr};
  float* f{nullptr};
  float* g1{nullptr};
  float* beta_sig{nullptr};
  float* g2{nullptr};
  float* o{nullptr};
  float* o_gated{nullptr};
  float* o_trace{nullptr};

  float* q_a{nullptr};
  float* q_all{nullptr};
  float* kv{nullptr};
  float* attn_out{nullptr};
  float* mla_gate{nullptr};
  float* scores{nullptr};
  float* dummy_gate{nullptr};
  /// Split-K decode attention scratch, allocated only when the switch is on:
  /// the hoisted absorbed q [heads][kv] and the partials
  /// m | l [heads][slots] and acc [heads][slots][kv], carved from one
  /// mla_splitk_bytes() buffer. Null on the serial arm.
  float* mla_sk_q{nullptr};
  float* mla_sk_m{nullptr};
  float* mla_sk_l{nullptr};
  float* mla_sk_acc{nullptr};
  /// Absorb arm scratch: the combined latent [heads][kv] and 1/sum [heads]
  /// of one decode row (the verify path keeps its own per chunk).
  float* mla_abs_lat{nullptr};
  float* mla_abs_inv{nullptr};

  float* gu{nullptr};
  float* mid{nullptr};
  float* down_out{nullptr};
  float* moe_down{nullptr};
  float* moe_logits{nullptr};
  float* logits{nullptr};

  int* ids{nullptr};
  float* router_w{nullptr};
  int* tokid{nullptr};

  /// Prompt-pass scratch, created on the first batched chunk.
  BatchBufs* batch{nullptr};

  /// Host sink of SetHiddenCapture: [row][tap][hc * H] for the last Step or
  /// Prefill call, and the block ids of the taps in order.
  std::vector<float> capture;
  std::vector<std::uint32_t> capture_layers;
  bool capture_enabled{false};
  /// SaveState's device copy of the RDA conv history and delta S (two
  /// buffers per RDA block) with the saved position.
  std::vector<float*> saved;
  bool saved_valid{false};
  std::uint32_t saved_pos{0};

  float* F(std::size_t n) {
    void* p = DevAlloc(n * sizeof(float));
    if (p == nullptr) {
      return nullptr;
    }
    owned.push_back(p);
    bytes += n * sizeof(float);
    return static_cast<float*>(p);
  }

  /// Raw (non-float) buffer, tracked so it is freed with the state.
  void* Raw(std::size_t n) {
    void* p = DevAlloc(n);
    if (p != nullptr) {
      owned.push_back(p);
      bytes += n;
    }
    return p;
  }

  ~DevState() {
    delete batch;
    for (void* p : owned) {
      (void)hipFree(p);
    }
  }
};

// ---------------------------------------------------------------------------
// The model's device weights plus the trace seam.
// ---------------------------------------------------------------------------
struct ModelWeightsDev {
  DevTensor token_embd;
  DevVector output_norm;
  DevTensor output;
  std::vector<DevLayer> layers;
  float* helmert{nullptr};
  Allocs allocs;
};

}  // namespace

/// The chunk length of the batched prompt pass: the default unless
/// SUPERROC_RAON1_PF_CHUNK asks for a larger one, rounded down to whole
/// attention sub-batches so a chunk never splits one.
std::uint32_t PrefillChunkTokens() {
  const char* env = std::getenv("SUPERROC_RAON1_PF_CHUNK");
  if (env == nullptr || env[0] == '\0') {
    return kPrefillChunk;
  }
  char* end = nullptr;
  const unsigned long asked = std::strtoul(env, &end, 10);
  if (end == env || *end != '\0' || asked <= kPrefillChunk) {
    return kPrefillChunk;
  }
  std::uint32_t n = static_cast<std::uint32_t>(
      asked > kPrefillChunkMax ? kPrefillChunkMax : asked);
  const std::uint32_t batch = static_cast<std::uint32_t>(kMlaTokBatch);
  n -= n % batch;
  return n < kPrefillChunk ? kPrefillChunk : n;
}

struct Model::Impl {
  Config config;
  ModelWeightsDev w;
  std::string name;
  BackendKind backend{BackendKind::kRocm};
  bool backends_ready{false};
  Trace trace;
  bool failed{false};
  std::string failure;

  [[nodiscard]] bool Gemv(const DevTensor& t, const float* x, float* y,
                          std::uint32_t M, std::uint32_t K,
                          hipStream_t stream) {
    if (t.p == nullptr) {
      failed = true;
      failure = "raon1: GEMV with an unbound tensor";
      return false;
    }
    qh::LaunchGEMV(t.p, t.type, x, y, M, K, stream);
    return true;
  }

  /// A prompt-pass projection y [batch][M] = x [batch][K] . t[M][K]^T: the
  /// raon1 F32 tile on F32 weights; on Q8_0 / K-quant weights qwen's
  /// F32-activation prefill GEMM, whose per-block dot is the decode GEMV's
  /// own arithmetic (so the batched pass reproduces the step path's numbers;
  /// the Q8_1-activation WMMA GEMM moves this model's perplexity by 0.7 %).
  /// `t` may be one expert's block of a stack.
  bool Gemm(const DevTensor& t, const void* w, const float* x, float* y,
            std::uint32_t batch, std::uint32_t M, std::uint32_t K,
            hipStream_t stream) {
    if (w == nullptr) {
      failed = true;
      failure = "raon1: GEMM with an unbound tensor";
      return false;
    }
    if (t.type == GgmlType::kF32) {
      rk::f32_gemm(x, static_cast<const float*>(w), y, static_cast<int>(batch),
                   static_cast<int>(M), static_cast<int>(K), stream);
      return true;
    }
    // SUPERROC_RAON1_PF_EXP16: sixteen rows share each Q8_0 weight read.
    // Sixteen is the qwen exact kernel's widest instantiation and its
    // per-row dot order is the width-8 launch's own, so the gates (texts and
    // PPL) decide whether this route stays bit-identical.
    if (t.type == GgmlType::kQ8_0 && batch > 8 && PrefillExpertRows16()) {
      rk::expert_q8_rows16(w, x, y, static_cast<int>(batch),
                           static_cast<int>(M), static_cast<int>(K), stream);
      return true;
    }
    if (t.type != GgmlType::kQ8_0 && t.type != GgmlType::kQ4_K &&
        t.type != GgmlType::kQ6_K) {
      failed = true;
      failure = "raon1: no batched GEMM for the weight type of a projection";
      return false;
    }
    qh::LaunchBatchedQuantGEMMFp32(t.type, w, x, y, batch, M, K, stream);
    return true;
  }

  bool DenseGrouped(const DevTensor& t, const float* x, float* y, BatchBufs& b,
                    std::uint32_t batch, std::uint32_t M, std::uint32_t K,
                    hipStream_t stream, const char* site, std::uint32_t layer) {
    if (PrefillDenseGrouped() == 0) {
      return Gemm(t, t.p, x, y, batch, M, K, stream);
    }
    if (t.p == nullptr) {
      failed = true;
      failure = "raon1: dense grouped GEMM with an unbound tensor";
      return false;
    }
    if (t.type != GgmlType::kQ8_0 && t.type != GgmlType::kQ4_K &&
        t.type != GgmlType::kQ5_0 && t.type != GgmlType::kQ6_K) {
      static bool logged = false;
      if (!logged) {
        logged = true;
        std::fprintf(stderr,
                     "raon1: dense grouped: unsupported tensor type %d, "
                     "keeping the exact path\n",
                     static_cast<int>(t.type));
      }
      return Gemm(t, t.p, x, y, batch, M, K, stream);
    }
    if (!b.EnsureDenseGroup(static_cast<int>(b.chunk_tokens))) {
      failed = true;
      failure = "raon1: allocating the dense grouped scratch";
      return false;
    }
    const int n = static_cast<int>(batch);
    const int k = static_cast<int>(K);
    const int m = static_cast<int>(M);
    const int tiles = (n + 15) / 16;
    const auto run_grouped = [&]() {
      // The =2 route: the chassis pre-quantized dense GEMM on a block Q8_1
      // staging of the chunk (shared by consecutive projections that read
      // the same rows, like the =1 key). Other weight types keep the =1
      // form below.
      if (PrefillDenseGrouped() == 2 &&
          (t.type == GgmlType::kQ8_0 || t.type == GgmlType::kQ4_K ||
           t.type == GgmlType::kQ6_K)) {
        if (b.dense_q8b_src != x || b.dense_q8b_n != n || b.dense_q8b_k != k) {
          qh::LaunchQuantizeActivationQ8_1FromFp32(
              x, b.dense_q8b, static_cast<std::size_t>(n),
              static_cast<std::size_t>(k), stream);
          b.dense_q8b_src = x;
          b.dense_q8b_n = n;
          b.dense_q8b_k = k;
        }
        qh::LaunchBatchedQuantGEMMPreQuantized(
            t.type, t.p, b.dense_q8b, y, static_cast<std::size_t>(n),
            static_cast<std::size_t>(m), static_cast<std::size_t>(k), stream);
        return true;
      }
      // Quantise x unless the staged tiles already hold exactly these rows
      // (the wqkv / w_g pair). The key is dropped whenever x's buffer is
      // rewritten in place, so a hit is the same rows, same chunk.
      if (b.dense_q8_src != x || b.dense_q8_n != n || b.dense_q8_k != k) {
        if (ling3_wmma_quant(x, nullptr, nullptr, b.dense_q8, n, k) !=
            LING3_OK) {
          failed = true;
          failure = "raon1: dense grouped: activation quantisation";
          return false;
        }
        b.dense_q8_src = x;
        b.dense_q8_n = n;
        b.dense_q8_k = k;
      }
      const int hg[5] = {0, 0, n, 0, tiles};
      if (hipMemcpyAsync(b.dense_grp, hg, sizeof(hg), hipMemcpyHostToDevice,
                         stream) != hipSuccess) {
        failed = true;
        failure = HipError("raon1: dense grouped: uploading the single group");
        return false;
      }
      const int* ge = b.dense_grp;
      const int* go = b.dense_grp + 1;
      const int* gc = b.dense_grp + 2;
      const int* gz = b.dense_grp + 3;
      bool launched = false;
      if (t.type == GgmlType::kQ8_0) {
        launched = rk::moe_grp_q8(t.p, 0, ge, go, gc, gz, 1, tiles, b.dense_q8,
                                  y, k, m, stream);
      } else if (t.type == GgmlType::kQ4_K) {
        launched = rk::moe_grp_q4k(t.p, 0, ge, go, gc, gz, 1, tiles, b.dense_q8,
                                   y, k, m, stream);
      } else if (t.type == GgmlType::kQ5_0) {
        launched = rk::moe_grp_q5_0(t.p, 0, ge, go, gc, gz, 1, tiles,
                                    b.dense_q8, y, k, m, stream);
      } else {
        launched = rk::moe_grp_q6k(t.p, 0, ge, go, gc, gz, 1, tiles, b.dense_q8,
                                   y, k, m, stream);
      }
      if (!launched) {
        failed = true;
        failure = "raon1: dense grouped GEMM refused the shape";
        return false;
      }
      return true;
    };
    if (!DenseShadow()) {
      return run_grouped();
    }
    // Shadow: the exact GEMM runs first into y and is copied back, then the
    // grouped call runs into y; the same-input comparison below shows the
    // grouped call's own error. y keeps the grouped output either way.
    if (!Gemm(t, t.p, x, y, batch, M, K, stream)) {
      return false;
    }
    if (hipDeviceSynchronize() != hipSuccess) {
      failed = true;
      failure = HipError("raon1: dense shadow: syncing the exact GEMM");
      return false;
    }
    const std::size_t elems = static_cast<std::size_t>(n) * m;
    std::vector<float> host_e(elems);
    if (hipMemcpy(host_e.data(), y, elems * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      failed = true;
      failure = HipError("raon1: dense shadow: reading the exact output");
      return false;
    }
    if (!run_grouped()) {
      return false;
    }
    if (hipDeviceSynchronize() != hipSuccess) {
      failed = true;
      failure = HipError("raon1: dense shadow: syncing the grouped GEMM");
      return false;
    }
    std::vector<float> host_g(elems);
    if (hipMemcpy(host_g.data(), y, elems * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      failed = true;
      failure = HipError("raon1: dense shadow: reading the grouped output");
      return false;
    }
    double dot = 0, ee = 0, gg = 0, maxrel = 0;
    for (std::size_t i = 0; i < elems; ++i) {
      const double e = host_e[i];
      const double g = host_g[i];
      dot += e * g;
      ee += e * e;
      gg += g * g;
      const double d = std::fabs(g - e);
      const double a = std::fabs(e);
      const double r = (a > 1e-6) ? d / a : d;
      if (r > maxrel) {
        maxrel = r;
      }
    }
    const double cos = (ee > 0 && gg > 0) ? dot / std::sqrt(ee * gg) : 0;
    std::printf(
        "DENSE_SHADOW layer=%u site=%s n=%d m=%d k=%d cos=%.9f "
        "maxrel=%.3g\n",
        layer, site, n, m, k, cos, maxrel);
    std::fflush(stdout);
    return true;
  }

  void Emit(const Trace& trace, std::uint32_t block, const char* name,
            const float* dev, std::size_t n, hipStream_t /*stream*/) const {
    if (!trace) {
      return;
    }
    std::vector<float> host(n);
    if (n > 0 && hipMemcpy(host.data(), dev, n * sizeof(float),
                           hipMemcpyDeviceToHost) != hipSuccess) {
      return;
    }
    trace(block, name, host.data(), n);
  }

  /// Creates the chunk-capacity scratch of `st` unless it already exists.
  /// (The dense grouped route's one-group call is defined inline beside Gemm
  /// above, so no separate declaration is needed here.)
  bool EnsureBatch(DevState& st, const Config& c);

  /// Creates the small-m path's split-K attention scratch unless it
  /// already exists.
  bool EnsureSmallM(DevState& st);

  /// Appends one SUPERROC_RAON1_MOE_DUMP record (see MoeDumpPath): uint32
  /// layer, uint32 rows, then rows*width float32 copied off the device.
  bool DumpMoeRouted(const char* path, std::uint32_t layer, const float* dev,
                     int rows, int width);

  /// One chunk of the batched prompt pass; see Model::Prefill.
  bool PrefillChunk(const std::int32_t* tokens, std::uint32_t n, DevState& st,
                    std::span<float> logits, float* all_logits_chunk,
                    std::string* error_msg, bool prompt_pass);
};

Model::~Model() = default;

const Config& Model::config() const noexcept {
  return impl_->config;
}

std::string Model::ModelName() const {
  return impl_ ? impl_->name : "raon1";
}

std::size_t Model::ResidentBytes() const noexcept {
  return impl_ ? impl_->w.allocs.bytes : 0;
}

void Model::SetTrace(Trace trace) {
  if (impl_) {
    impl_->trace = std::move(trace);
  }
}

bool Model::Init(const std::string& model_path, const ModelOptions& options,
                 std::string* error_msg) {
  options_ = options;
  if (options.backend != BackendKind::kRocm) {
    if (error_msg != nullptr) {
      *error_msg =
          "raon1: the CPU backend of this engine is not wired; construct the "
          "scalar oracle (ReferenceModel) directly for a comparison";
    }
    return false;
  }

  std::string error;
  auto reader = core::GgufReader::OpenFile(model_path, &error);
  if (!reader) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: cannot open " + model_path + ": " + error;
    }
    return false;
  }
  auto bound = ModelWeights::Bind(*reader, &error);
  if (!bound.has_value()) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: cannot bind " + model_path + ": " + error;
    }
    return false;
  }
  const ModelWeights& w = *bound;
  const Config& c = w.config;

  // The kernels' fixed tiles: refuse the artifact rather than mis-execute.
  // hc_pre's tiles are sized for the 4-stream graph, d5 holds one factor per
  // head (64 threads), and the Q8_0 activation rows assume 32-element blocks.
  if (c.hc_count != 4) {
    if (error_msg != nullptr) {
      *error_msg =
          "raon1: the hyper-connection kernels are written for the "
          "4-stream graph, not hc_count " +
          std::to_string(c.hc_count);
    }
    return false;
  }
  if (c.num_heads > 64) {
    if (error_msg != nullptr) {
      *error_msg =
          "raon1: the erase/write gate supports at most 64 heads, not " +
          std::to_string(c.num_heads);
    }
    return false;
  }
  if (c.hidden_size % 32 != 0) {
    if (error_msg != nullptr) {
      *error_msg =
          "raon1: hidden_size must be a multiple of 32 for the Q8_0 "
          "GEMVs, not " +
          std::to_string(c.hidden_size);
    }
    return false;
  }

  // Weight-format contracts of the shared kernels, refused before upload
  // rather than misread on the device: the ling3 embedding row decodes
  // F32/Q5_K/Q6_K/Q8_0 and raon1_kernels the Q4_K row; every projection is a
  // GEMV type (F32, BF16, Q8_0, Q4_K, Q6_K); the conv taps feed ling3's
  // KDA conv as F32; the MLA absorbed attention reads F32 (a Q8_0 / Q6_K
  // copy is dequantized at load); the inkling2 router takes an F32 gate
  // matrix and bias; the expert kernels read Q8_0 or Q4_K (gate/up) and
  // Q8_0 or Q5_0 (down).
  const auto embedding_type_ok = [](core::GgmlType t) {
    return t == core::GgmlType::kF32 || t == core::GgmlType::kQ5_K ||
           t == core::GgmlType::kQ6_K || t == core::GgmlType::kQ8_0 ||
           t == core::GgmlType::kQ4_K;
  };
  if (!embedding_type_ok(w.token_embd.type)) {
    if (error_msg != nullptr) {
      *error_msg =
          "raon1: token_embd has a storage type the embedding row "
          "cannot decode";
    }
    return false;
  }
  const auto mla_matrix_ok = [](core::GgmlType t) {
    return t == core::GgmlType::kF32 || t == core::GgmlType::kBF16 ||
           t == core::GgmlType::kQ8_0 || t == core::GgmlType::kQ6_K;
  };
  constexpr bool (*expert_gateup_ok)(GgmlType) = [](GgmlType t) constexpr {
    return t == GgmlType::kQ8_0 || t == GgmlType::kQ4_K;
  };
  constexpr bool (*expert_down_ok)(GgmlType) = [](GgmlType t) constexpr {
    return t == GgmlType::kQ8_0 || t == GgmlType::kQ5_0;
  };
  // Every 2-D projection of the block, checked against its kernel's contract:
  // a GEMV type whose row length is a whole number of its blocks (the quant
  // kernels read whole blocks only).
  const auto gemv_tensor_ok = [](const TensorRef& t) {
    if (!IsGemvType(t.type)) {
      return false;
    }
    const std::size_t qk = quant::QuantizedBlockElements(t.type);
    return qk == 0 || t.cols % qk == 0;
  };
  const auto gemv_tensors_ok = [&](std::initializer_list<TensorRef> ts) {
    for (const TensorRef& t : ts) {
      if (!gemv_tensor_ok(t)) {
        return false;
      }
    }
    return true;
  };
  const auto expert_tensor_ok = [&](const TensorRef& t,
                                    bool (*type_ok)(GgmlType)) {
    const std::size_t qk = quant::QuantizedBlockElements(t.type);
    return type_ok(t.type) && qk != 0 && t.cols % qk == 0;
  };
  // The stacked uploads pair tensors of one type and width; a mismatch is
  // refused here, before anything is uploaded.
  const auto stackable = [](const TensorRef& a, const TensorRef& b) {
    return !a.empty() && !b.empty() && a.type == b.type && a.cols == b.cols &&
           a.experts == b.experts;
  };
  for (std::uint32_t il = 0; il < c.block_count; ++il) {
    const LayerWeights& l = w.layers[il];
    const std::string where = "raon1: block " + std::to_string(il);
    if (!gemv_tensors_ok({l.hc_attn.fn, l.hc_ffn.fn})) {
      if (error_msg != nullptr) {
        *error_msg = where +
                     " hyper-connection selector is not a block-aligned GEMV "
                     "type";
      }
      return false;
    }
    if (l.mla) {
      const MlaWeights& m = l.mla_w;
      if (!gemv_tensors_ok({m.wq_a, m.wq_b, m.wkv_a_mqa, m.wqkv_gate, m.wo})) {
        if (error_msg != nullptr) {
          *error_msg = where + " has an MLA projection the GEMV cannot decode";
        }
        return false;
      }
      if (!mla_matrix_ok(m.wk_b.type) || !mla_matrix_ok(m.wv_b.type)) {
        if (error_msg != nullptr) {
          *error_msg = where +
                       " has an MLA wk_b / wv_b the MLA kernels "
                       "cannot read";
        }
        return false;
      }
    } else {
      const RdaWeights& r = l.rda;
      if (r.conv_q.type != core::GgmlType::kF32 ||
          r.conv_k.type != core::GgmlType::kF32 ||
          r.conv_v.type != core::GgmlType::kF32) {
        if (error_msg != nullptr) {
          *error_msg = where + " conv taps are not F32";
        }
        return false;
      }
      if (!gemv_tensors_ok({r.wq, r.wk, r.wv, r.w_f_a, r.w_f_b, r.w_beta,
                            r.w_rda, r.w_g, r.wo})) {
        if (error_msg != nullptr) {
          *error_msg = where + " has an RDA projection the GEMV cannot decode";
        }
        return false;
      }
      if (!stackable(r.wq, r.wk) || !stackable(r.wq, r.wv) ||
          !stackable(r.w_f_a, r.w_beta) || !stackable(r.w_f_a, r.w_rda)) {
        if (error_msg != nullptr) {
          *error_msg = where +
                       " q / k / v or f_a / beta / rda projections "
                       "cannot be stacked";
        }
        return false;
      }
    }
    if (il < c.leading_dense_block_count) {
      if (!gemv_tensors_ok({l.dense.gate, l.dense.up, l.dense.down})) {
        if (error_msg != nullptr) {
          *error_msg = where +
                       " has a dense FFN projection the GEMV cannot "
                       "decode";
        }
        return false;
      }
      if (!stackable(l.dense.gate, l.dense.up)) {
        if (error_msg != nullptr) {
          *error_msg = where + " dense gate / up cannot be stacked";
        }
        return false;
      }
    } else {
      const MoeWeights& mo = l.moe;
      if (mo.gate_inp.type != core::GgmlType::kF32 &&
          mo.gate_inp.type != core::GgmlType::kBF16) {
        if (error_msg != nullptr) {
          *error_msg = where + " router matrix is not a dense float type";
        }
        return false;
      }
      if (!expert_tensor_ok(mo.gate_exps, expert_gateup_ok) ||
          !expert_tensor_ok(mo.up_exps, expert_gateup_ok) ||
          mo.gate_exps.type != mo.up_exps.type ||
          mo.gate_exps.rows != mo.up_exps.rows) {
        if (error_msg != nullptr) {
          *error_msg = where +
                       " expert gate/up weights are not block-aligned "
                       "Q8_0 or Q4_K";
        }
        return false;
      }
      if (!expert_tensor_ok(mo.down_exps, expert_down_ok)) {
        if (error_msg != nullptr) {
          *error_msg = where + " expert down weights are not Q8_0 or Q5_0";
        }
        return false;
      }
      if (!gemv_tensors_ok({mo.shared.gate, mo.shared.up, mo.shared.down})) {
        if (error_msg != nullptr) {
          *error_msg = where +
                       " has a shared-expert projection the GEMV "
                       "cannot decode";
        }
        return false;
      }
      if (!stackable(mo.shared.gate, mo.shared.up)) {
        if (error_msg != nullptr) {
          *error_msg = where + " shared gate / up cannot be stacked";
        }
        return false;
      }
    }
  }
  if (!gemv_tensor_ok(w.output)) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: output.weight is not a block-aligned GEMV type";
    }
    return false;
  }

  auto impl = std::make_unique<Impl>();
  impl->config = c;
  impl->name =
      std::string(reader->GetMetadataString("general.name").value_or("raon1"));
  impl->backend = options.backend;

  // Constant Helmert matrix, computed exactly as reference.cpp does.
  {
    const std::size_t hc = c.hc_count;
    const std::size_t nm = hc - 1;
    std::vector<float> helm(hc * nm, 0.0F);
    for (std::size_t i = 0; i < hc; ++i) {
      for (std::size_t j = 0; j < nm; ++j) {
        helm[i * nm + j] =
            (i <= j ? 1.0F : (i == j + 1 ? -static_cast<float>(j + 1) : 0.0F)) /
            std::sqrt(static_cast<float>((j + 1) * (j + 2)));
      }
    }
    void* p = impl->w.allocs.Add(helm.size() * sizeof(float));
    if (p == nullptr || !DevCopy(p, helm.data(), helm.size() * sizeof(float))) {
      if (error_msg != nullptr) {
        *error_msg = "raon1: uploading the Helmert matrix";
      }
      return false;
    }
    impl->w.helmert = static_cast<float*>(p);
  }

  std::string uerr;
  auto up_t = [&](const TensorRef& t, DevTensor* out) {
    return UpTensor(t, out, &impl->w.allocs, &uerr);
  };
  auto up_v = [&](const VectorRef& v, DevVector* out) {
    return UpVector(v, out, &impl->w.allocs, &uerr);
  };
  auto up_mla = [&](const TensorRef& t, DevTensor* out) {
    return UpMlaMatrixF32(t, out, &impl->w.allocs, &uerr);
  };
  auto up_s = [&](std::initializer_list<TensorRef> parts, DevTensor* out) {
    return UpStacked(parts, out, &impl->w.allocs, &uerr);
  };

  bool ok = up_t(w.token_embd, &impl->w.token_embd) &&
            up_v(w.output_norm, &impl->w.output_norm) &&
            up_t(w.output, &impl->w.output);
  if (!ok) {
    if (error_msg != nullptr) {
      *error_msg = uerr;
    }
    return false;
  }

  impl->w.layers.resize(c.block_count);
  for (std::uint32_t il = 0; il < c.block_count && ok; ++il) {
    const LayerWeights& l = w.layers[il];
    DevLayer& d = impl->w.layers[il];
    d.mla = l.mla;
    ok = ok && up_v(l.attn_norm, &d.attn_norm) && up_v(l.ffn_norm, &d.ffn_norm);
    ok = ok && up_t(l.hc_attn.fn, &d.hc_attn.fn) &&
         up_v(l.hc_attn.base, &d.hc_attn.base) &&
         up_v(l.hc_attn.scale, &d.hc_attn.scale) &&
         up_t(l.hc_ffn.fn, &d.hc_ffn.fn) &&
         up_v(l.hc_ffn.base, &d.hc_ffn.base) &&
         up_v(l.hc_ffn.scale, &d.hc_ffn.scale);
    if (!ok) {
      break;
    }
    if (!l.mla) {
      const RdaWeights& r = l.rda;
      DevRda& dr = d.rda;
      ok = up_s({r.wq, r.wk, r.wv}, &dr.wqkv) && up_t(r.conv_q, &dr.conv_q) &&
           up_t(r.conv_k, &dr.conv_k) && up_t(r.conv_v, &dr.conv_v) &&
           up_s({r.w_f_a, r.w_beta, r.w_rda}, &dr.w_fbr) &&
           up_t(r.w_f_b, &dr.w_f_b) && up_t(r.w_g, &dr.w_g) &&
           up_t(r.wo, &dr.wo) && up_v(r.a, &dr.a) &&
           up_v(r.dt_bias, &dr.dt_bias) && up_v(r.o_norm, &dr.o_norm);
      // The prompt pass's second copies. The decay-gate stack and w_f_b above
      // stay exact; the hyper-connection mixes stay F32 (their input buffer
      // changes every layer, so each launch would quantise again).
      if (ok && PrefillF32Q8() != 0) {
        ok = UpStackedQ8({r.w_f_a, r.w_beta, r.w_rda}, &dr.w_fbr_q8,
                         &impl->w.allocs, &uerr) &&
             UpTensorQ8(r.w_f_b, &dr.w_f_b_q8, &impl->w.allocs, &uerr);
      }
    } else {
      const MlaWeights& m = l.mla_w;
      DevMla& dm = d.mla_w;
      ok = up_t(m.wq_a, &dm.wq_a) && up_v(m.q_a_norm, &dm.q_a_norm) &&
           up_t(m.wq_b, &dm.wq_b) && up_t(m.wkv_a_mqa, &dm.wkv_a_mqa) &&
           up_v(m.kv_a_norm, &dm.kv_a_norm) && up_mla(m.wk_b, &dm.wk_b) &&
           up_mla(m.wv_b, &dm.wv_b) && up_t(m.wqkv_gate, &dm.wqkv_gate) &&
           up_t(m.wo, &dm.wo);
      // wq_a rows then wkv_a_mqa rows in one buffer for the merged prompt
      // GEMM. A pair that does not stack (mixed types) keeps two launches.
      if (ok && PrefillDenseMerge() && !m.wq_a.empty() &&
          !m.wkv_a_mqa.empty() && m.wq_a.type == m.wkv_a_mqa.type &&
          m.wq_a.cols == m.wkv_a_mqa.cols &&
          m.wq_a.experts == m.wkv_a_mqa.experts) {
        std::string stack_err;
        if (!UpStacked({m.wq_a, m.wkv_a_mqa}, &dm.wqa_kva, &impl->w.allocs,
                       &stack_err)) {
          dm.wqa_kva.p = nullptr;
        }
      }
      // ling3's absorbed-attention kernels index wk_b / wv_b as float rows,
      // so after the upload they must be F32 whatever the file stored (BF16
      // is widened, Q8_0 / Q6_K dequantized); anything else fails the load
      // here rather than reaching the kernel as packed bytes.
      if (ok &&
          (dm.wk_b.type != GgmlType::kF32 || dm.wv_b.type != GgmlType::kF32)) {
        uerr = "raon1: block " + std::to_string(il) +
               " MLA wk_b / wv_b did not upload as F32";
        ok = false;
      }
      if (ok && MlaAbsorbEnabled()) {
        ok = UpAbsorbTranspose(m.wk_b, c.kv_lora_rank, c.MlaQkNopeDim(),
                               &dm.wk_b_abs, &impl->w.allocs, &uerr) &&
             UpAbsorbTranspose(m.wv_b, c.value_length_mla, c.kv_lora_rank,
                               &dm.wv_b_abs, &impl->w.allocs, &uerr);
      }
    }
    if (!ok) {
      break;
    }
    if (il < c.leading_dense_block_count) {
      ok = up_s({l.dense.gate, l.dense.up}, &d.dense.gate_up) &&
           up_t(l.dense.down, &d.dense.down);
    } else {
      const MoeWeights& m = l.moe;
      DevMoe& dm = d.moe;
      ok = up_t(m.gate_inp, &dm.gate_inp) &&
           up_v(m.probs_bias, &dm.probs_bias) &&
           up_s({m.gate_exps, m.up_exps}, &dm.gate_up_exps) &&
           up_t(m.down_exps, &dm.down_exps) &&
           up_s({m.shared.gate, m.shared.up}, &dm.shared.gate_up) &&
           up_t(m.shared.down, &dm.shared.down);
    }
  }
  if (!ok) {
    if (error_msg != nullptr) {
      *error_msg = uerr.empty() ? "raon1: uploading the block weights" : uerr;
    }
    return false;
  }

  max_context_ =
      options.max_context != 0 ? options.max_context : c.context_length;
  impl->backends_ready = true;
  impl_ = std::move(impl);
  return true;
}

std::shared_ptr<Model> Model::Load(const std::string& model_path,
                                   const ModelOptions& options,
                                   std::string* error_msg) {
  auto model = std::shared_ptr<Model>(new Model());
  if (!model->Init(model_path, options, error_msg)) {
    return nullptr;
  }
  return model;
}

void* Model::NewState(std::uint32_t max_context, std::string* error_msg) const {
  if (!impl_ || !impl_->backends_ready) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: NewState on an unloaded model";
    }
    return nullptr;
  }
  const Config& c = impl_->config;
  const std::size_t H = c.hidden_size;
  const std::size_t hc = c.hc_count;
  const std::size_t inner = c.KdaInnerSize();
  const std::size_t hd = c.kda_head_dim;
  const std::size_t heads = c.num_heads;
  const std::size_t kc = c.ssm_conv_kernel;
  const std::size_t kvl = c.kv_lora_rank;
  const std::size_t rot = c.rotary_dim;
  const std::size_t kv_a = kvl + rot;
  const std::size_t ff_dense = c.feed_forward_length;
  const std::size_t ff_shared = c.SharedFfnLength();
  const std::size_t ff_expert = c.expert_ffn_length;
  const std::size_t used = c.expert_used_count;
  const std::size_t fbr = c.ssm_time_step_rank + 2 * heads;

  auto st = std::make_unique<DevState>();
  st->max_ctx = max_context;
  st->conv.assign(c.block_count, nullptr);
  st->ssm.assign(c.block_count, nullptr);
  st->mla_cache.assign(c.block_count, nullptr);

  std::size_t conv_f = 3 * (kc - 1) * inner;
  std::size_t ssm_f = heads * hd * hd;

  auto alloc = [&](float** slot, std::size_t n) {
    *slot = st->F(n);
    return *slot != nullptr;
  };

  bool ok = true;
  for (std::uint32_t il = 0; il < c.block_count && ok; ++il) {
    if (c.IsMla(il)) {
      ok = alloc(&st->mla_cache[il], kv_a * max_context);
    } else {
      ok = alloc(&st->conv[il], conv_f) && alloc(&st->ssm[il], ssm_f);
    }
  }

  const std::size_t ff_max = std::max({ff_dense, used * ff_expert, ff_shared});
  const std::size_t mid_max = ff_max;

  ok = ok && alloc(&st->emb, H) && alloc(&st->streams_a, hc * H) &&
       alloc(&st->streams_b, hc * H) && alloc(&st->cur, H) &&
       alloc(&st->tail, H) && alloc(&st->branch, H) &&
       alloc(&st->mixes_in, c.HcMixDim()) && alloc(&st->mixes, c.HcMixDim()) &&
       alloc(&st->pre, hc) && alloc(&st->post, hc) && alloc(&st->comb, hc * hc);
  ok = ok && alloc(&st->proj, 3 * inner) && alloc(&st->q, inner) &&
       alloc(&st->k, inner) && alloc(&st->v, inner) && alloc(&st->fbr, fbr) &&
       alloc(&st->f, inner) && alloc(&st->g1, inner) &&
       alloc(&st->beta_sig, heads) && alloc(&st->g2, inner) &&
       alloc(&st->o, inner) && alloc(&st->o_gated, inner) &&
       alloc(&st->o_trace, inner);
  st->f_a = st->fbr;
  st->beta_raw = st->fbr != nullptr ? st->fbr + c.ssm_time_step_rank : nullptr;
  st->delta = st->beta_raw != nullptr ? st->beta_raw + heads : nullptr;
  ok = ok && alloc(&st->q_a, c.q_lora_rank) &&
       alloc(&st->q_all, c.MlaQOutDim()) && alloc(&st->kv, kv_a) &&
       alloc(&st->attn_out, c.MlaOutDim()) &&
       alloc(&st->mla_gate, c.MlaOutDim()) &&
       alloc(&st->scores, heads * max_context) && alloc(&st->dummy_gate, heads);
  if (MlaSplitkEnabled() || MlaAbsorbEnabled()) {
    // The hoisted absorbed q plus one m | l | acc partial set sized by
    // ling3 (fixed kMlaSplitkMaxSlices slots, independent of the context).
    ::ling3::MlaShape sk_sh;
    sk_sh.n_head = static_cast<int>(heads);
    sk_sh.kv = static_cast<int>(kvl);
    const std::size_t sk_slots =
        static_cast<std::size_t>(::ling3::kMlaSplitkMaxSlices);
    float* parts = st->F(::ling3::mla_splitk_bytes(sk_sh) / sizeof(float));
    ok = ok && alloc(&st->mla_sk_q, heads * kvl) && parts != nullptr;
    if (ok) {
      st->mla_sk_m = parts;
      st->mla_sk_l = parts + heads * sk_slots;
      st->mla_sk_acc = parts + 2 * heads * sk_slots;
    }
    if (MlaAbsorbEnabled()) {
      // The combined latent and 1/sum of the absorb arm's reduce (one row in
      // the decode step; the verify path keeps its own in the chunk scratch).
      ok = ok && alloc(&st->mla_abs_lat, heads * kvl) &&
           alloc(&st->mla_abs_inv, heads);
    }
  }
  ok = ok && alloc(&st->gu, 2 * ff_max) && alloc(&st->mid, mid_max) &&
       alloc(&st->down_out, H) && alloc(&st->moe_down, used * H) &&
       alloc(&st->moe_logits, c.expert_count) &&
       alloc(&st->logits, c.vocab_size);
  st->ids = static_cast<int*>(st->Raw(used * sizeof(int)));
  st->router_w = static_cast<float*>(st->Raw(used * sizeof(float)));
  st->tokid = static_cast<int*>(st->Raw(sizeof(int)));
  ok = ok && st->ids != nullptr && st->router_w != nullptr &&
       st->tokid != nullptr && st->scores != nullptr && st->logits != nullptr;
  if (!ok) {
    if (error_msg != nullptr) {
      *error_msg = HipError("raon1: allocating the session state");
    }
    return nullptr;
  }

  // The MLA decode gate is bypassed (sigmoid(100) == 1.0f); the per-channel
  // gate is applied afterwards with inkling2's sigmoid multiply.
  {
    std::vector<float> ones(heads, 100.0F);
    if (!DevCopy(st->dummy_gate, ones.data(), heads * sizeof(float))) {
      if (error_msg != nullptr) {
        *error_msg = HipError("raon1: publishing the MLA gate bypass");
      }
      return nullptr;
    }
  }

  DevState* raw = st.release();
  ResetState(raw);
  return raw;
}

void Model::DestroyState(void* state) const noexcept {
  delete static_cast<DevState*>(state);
}

void Model::ResetState(void* state) const {
  if (state == nullptr || !impl_) {
    return;
  }
  DevState& st = *static_cast<DevState*>(state);
  const Config& c = impl_->config;
  const std::size_t inner = c.KdaInnerSize();
  const std::size_t hd = c.kda_head_dim;
  for (std::uint32_t il = 0; il < c.block_count; ++il) {
    if (c.IsMla(il)) {
      const std::size_t kv_a = c.kv_lora_rank + c.rotary_dim;
      DevZero(st.mla_cache[il], kv_a * st.max_ctx * sizeof(float));
    } else {
      DevZero(st.conv[il], 3 * (c.ssm_conv_kernel - 1) * inner * sizeof(float));
      DevZero(st.ssm[il], c.num_heads * hd * hd * sizeof(float));
    }
  }
  st.pos = 0;
  st.capture.clear();
  st.saved_valid = false;
}

// ---------------------------------------------------------------------------
// Speculative-target seams.
// ---------------------------------------------------------------------------
void Model::SetHiddenCapture(void* state,
                             std::span<const std::uint32_t> layer_ids,
                             bool enabled) const {
  if (!impl_ || state == nullptr) {
    return;
  }
  DevState& st = *static_cast<DevState*>(state);
  st.capture_layers.assign(layer_ids.begin(), layer_ids.end());
  st.capture_enabled = enabled && !layer_ids.empty();
  st.capture.clear();
}

std::span<const float> Model::GetHiddenCapture(
    void* state, std::uint32_t* row_width) const noexcept {
  if (row_width != nullptr) {
    *row_width = 0;
  }
  if (!impl_ || state == nullptr) {
    return {};
  }
  DevState& st = *static_cast<DevState*>(state);
  if (row_width != nullptr) {
    *row_width = static_cast<std::uint32_t>(st.capture_layers.size() *
                                            impl_->config.hc_count *
                                            impl_->config.hidden_size);
  }
  return std::span<const float>(st.capture.data(), st.capture.size());
}

bool Model::SaveState(void* state, std::string* error_msg) const {
  if (!impl_ || state == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: SaveState on an unloaded model or null state";
    }
    return false;
  }
  DevState& st = *static_cast<DevState*>(state);
  const Config& c = impl_->config;
  const std::size_t inner = c.KdaInnerSize();
  const std::size_t heads = c.num_heads;
  const std::size_t hd = c.kda_head_dim;
  const std::size_t conv_f = 3 * (c.ssm_conv_kernel - 1) * inner;
  const std::size_t ssm_f = heads * hd * hd;
  std::size_t rda_blocks = 0;
  for (std::uint32_t il = 0; il < c.block_count; ++il) {
    if (!c.IsMla(il)) {
      ++rda_blocks;
    }
  }
  if (st.saved.size() != 2 * rda_blocks) {
    st.saved.clear();
    st.saved.reserve(2 * rda_blocks);
    for (std::uint32_t il = 0; il < c.block_count; ++il) {
      if (c.IsMla(il)) {
        continue;
      }
      float* conv = st.F(conv_f);
      float* ssm = st.F(ssm_f);
      if (conv == nullptr || ssm == nullptr) {
        if (error_msg != nullptr) {
          *error_msg = HipError("raon1: allocating the saved recurrent state");
        }
        st.saved.clear();
        return false;
      }
      st.saved.push_back(conv);
      st.saved.push_back(ssm);
    }
  }
  std::size_t slot = 0;
  for (std::uint32_t il = 0; il < c.block_count; ++il) {
    if (c.IsMla(il)) {
      continue;
    }
    if (hipMemcpyAsync(st.saved[slot++], st.conv[il], conv_f * sizeof(float),
                       hipMemcpyDeviceToDevice, nullptr) != hipSuccess ||
        hipMemcpyAsync(st.saved[slot++], st.ssm[il], ssm_f * sizeof(float),
                       hipMemcpyDeviceToDevice, nullptr) != hipSuccess) {
      if (error_msg != nullptr) {
        *error_msg = HipError("raon1: copying the recurrent state aside");
      }
      return false;
    }
  }
  if (hipDeviceSynchronize() != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("raon1: waiting for the state save");
    }
    return false;
  }
  st.saved_pos = st.pos;
  st.saved_valid = true;
  return true;
}

bool Model::RestoreState(void* state, std::string* error_msg) const {
  if (!impl_ || state == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: RestoreState on an unloaded model or null state";
    }
    return false;
  }
  DevState& st = *static_cast<DevState*>(state);
  const Config& c = impl_->config;
  std::size_t rda_blocks = 0;
  for (std::uint32_t il = 0; il < c.block_count; ++il) {
    if (!c.IsMla(il)) {
      ++rda_blocks;
    }
  }
  if (!st.saved_valid || st.saved.size() != 2 * rda_blocks) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: RestoreState without a matching SaveState";
    }
    return false;
  }
  const std::size_t inner = c.KdaInnerSize();
  const std::size_t hd = c.kda_head_dim;
  const std::size_t heads = c.num_heads;
  const std::size_t conv_f = 3 * (c.ssm_conv_kernel - 1) * inner;
  const std::size_t ssm_f = heads * hd * hd;
  std::size_t slot = 0;
  for (std::uint32_t il = 0; il < c.block_count; ++il) {
    if (c.IsMla(il)) {
      continue;
    }
    if (hipMemcpyAsync(st.conv[il], st.saved[slot++], conv_f * sizeof(float),
                       hipMemcpyDeviceToDevice, nullptr) != hipSuccess ||
        hipMemcpyAsync(st.ssm[il], st.saved[slot++], ssm_f * sizeof(float),
                       hipMemcpyDeviceToDevice, nullptr) != hipSuccess) {
      if (error_msg != nullptr) {
        *error_msg = HipError("raon1: restoring the recurrent state");
      }
      return false;
    }
  }
  if (hipDeviceSynchronize() != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("raon1: waiting for the state restore");
    }
    return false;
  }
  st.pos = st.saved_pos;
  return true;
}

// ---------------------------------------------------------------------------
// Host-side snapshots for the serve continuation cache.
// ---------------------------------------------------------------------------

namespace {

/// Magic "RAON1SNV1" plus the payload version, the position and the state
/// dimensions a restore validates before touching the destination.
constexpr std::size_t kRaonSnapshotHeaderBytes = 64;
constexpr std::uint32_t kRaonSnapshotVersion = 1;

void PutU32(std::uint8_t* p, std::size_t off, std::uint32_t v) {
  std::memcpy(p + off, &v, sizeof(v));
}

void PutU64(std::uint8_t* p, std::size_t off, std::uint64_t v) {
  std::memcpy(p + off, &v, sizeof(v));
}

std::uint32_t GetU32(const std::uint8_t* p, std::size_t off) {
  std::uint32_t v = 0;
  std::memcpy(&v, p + off, sizeof(v));
  return v;
}

std::uint64_t GetU64(const std::uint8_t* p, std::size_t off) {
  std::uint64_t v = 0;
  std::memcpy(&v, p + off, sizeof(v));
  return v;
}

}  // namespace

std::size_t Model::SnapshotBytesAt(std::uint32_t position) const noexcept {
  if (!impl_) {
    return 0;
  }
  const Config& c = impl_->config;
  const std::size_t kv_a = c.kv_lora_rank + c.rotary_dim;
  const std::size_t inner = c.KdaInnerSize();
  const std::size_t conv_f = 3 * (c.ssm_conv_kernel - 1) * inner;
  const std::size_t ssm_f = c.num_heads * c.kda_head_dim * c.kda_head_dim;
  std::size_t bytes =
      kRaonSnapshotHeaderBytes +
      static_cast<std::size_t>(position) * sizeof(std::int32_t) +
      static_cast<std::size_t>(c.vocab_size) * sizeof(float);
  for (std::uint32_t il = 0; il < c.block_count; ++il) {
    bytes += c.IsMla(il)
                 ? static_cast<std::size_t>(position) * kv_a * sizeof(float)
                 : (conv_f + ssm_f) * sizeof(float);
  }
  return bytes;
}

bool Model::SaveSnapshot(void* state, std::span<const std::int32_t> tokens,
                         std::span<const float> logits,
                         std::vector<std::uint8_t>& out,
                         std::string* error_msg) const {
  if (!impl_ || state == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: SaveSnapshot on an unloaded model or null state";
    }
    return false;
  }
  const DevState& st = *static_cast<const DevState*>(state);
  const Config& c = impl_->config;
  const std::size_t kv_a = c.kv_lora_rank + c.rotary_dim;
  const std::size_t inner = c.KdaInnerSize();
  const std::size_t conv_f = 3 * (c.ssm_conv_kernel - 1) * inner;
  const std::size_t ssm_f = c.num_heads * c.kda_head_dim * c.kda_head_dim;
  const std::uint32_t pos = st.pos;
  auto fail = [&](const char* what) {
    if (error_msg != nullptr) {
      *error_msg = HipError(what);
    }
    return false;
  };
  if (tokens.size() != pos) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: SaveSnapshot token count does not match the state";
    }
    return false;
  }
  if (logits.size() != c.vocab_size) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: SaveSnapshot logits do not match the vocabulary";
    }
    return false;
  }
  out.assign(SnapshotBytesAt(pos), std::uint8_t{0});
  std::uint8_t* p = out.data();
  std::memcpy(p, "RAON1SNV1", 8);
  PutU32(p, 8, kRaonSnapshotVersion);
  PutU32(p, 12, pos);
  PutU32(p, 16, c.block_count);
  PutU64(p, 20, kv_a);
  PutU64(p, 28, conv_f);
  PutU64(p, 36, ssm_f);
  PutU64(p, 44, c.vocab_size);
  // Bytes 52..63 stay zero (reserved).
  std::size_t off = kRaonSnapshotHeaderBytes;
  // The held tokens and the last row's logits travel in the payload: the
  // pool restores them into the destination session, so a lease that covers
  // the whole prompt decodes from the snapshot's own frontier.
  const std::size_t tok_bytes =
      static_cast<std::size_t>(pos) * sizeof(std::int32_t);
  if (!tokens.empty()) {
    std::memcpy(p + off, tokens.data(), tok_bytes);
  }
  off += tok_bytes;
  const std::size_t logit_bytes =
      static_cast<std::size_t>(c.vocab_size) * sizeof(float);
  std::memcpy(p + off, logits.data(), logit_bytes);
  off += logit_bytes;
  // Every RDA block's conv history and delta S (position-independent), then
  // the MLA latent rows [0, pos) of every MLA block.
  for (std::uint32_t il = 0; il < c.block_count; ++il) {
    if (c.IsMla(il)) {
      continue;
    }
    const std::size_t conv_bytes = conv_f * sizeof(float);
    const std::size_t ssm_bytes = ssm_f * sizeof(float);
    if (hipMemcpy(p + off, st.conv[il], conv_bytes, hipMemcpyDeviceToHost) !=
        hipSuccess) {
      return fail("raon1: snapshotting the RDA conv history");
    }
    off += conv_bytes;
    if (hipMemcpy(p + off, st.ssm[il], ssm_bytes, hipMemcpyDeviceToHost) !=
        hipSuccess) {
      return fail("raon1: snapshotting the RDA delta state");
    }
    off += ssm_bytes;
  }
  for (std::uint32_t il = 0; il < c.block_count; ++il) {
    if (!c.IsMla(il)) {
      continue;
    }
    const std::size_t rows_bytes =
        static_cast<std::size_t>(pos) * kv_a * sizeof(float);
    if (rows_bytes > 0 && hipMemcpy(p + off, st.mla_cache[il], rows_bytes,
                                    hipMemcpyDeviceToHost) != hipSuccess) {
      return fail("raon1: snapshotting the MLA latent rows");
    }
    off += rows_bytes;
  }
  return off == out.size();
}

bool Model::RestoreSnapshot(void* state, std::span<const std::uint8_t> bytes,
                            std::vector<std::int32_t>& tokens,
                            std::vector<float>& logits,
                            std::string* error_msg) const {
  if (!impl_ || state == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: RestoreSnapshot on an unloaded model or null state";
    }
    return false;
  }
  auto fail = [&](const char* what) {
    if (error_msg != nullptr) {
      *error_msg = what;
    }
    return false;
  };
  auto fail_hip = [&](const char* what) {
    if (error_msg != nullptr) {
      *error_msg = HipError(what);
    }
    return false;
  };
  if (bytes.size() < kRaonSnapshotHeaderBytes ||
      std::memcmp(bytes.data(), "RAON1SNV1", 8) != 0) {
    return fail("raon1: snapshot header is invalid");
  }
  const std::uint8_t* p = bytes.data();
  if (GetU32(p, 8) != kRaonSnapshotVersion) {
    return fail("raon1: snapshot version is not supported");
  }
  const Config& c = impl_->config;
  const std::size_t kv_a = c.kv_lora_rank + c.rotary_dim;
  const std::size_t inner = c.KdaInnerSize();
  const std::size_t conv_f = 3 * (c.ssm_conv_kernel - 1) * inner;
  const std::size_t ssm_f = c.num_heads * c.kda_head_dim * c.kda_head_dim;
  const std::uint32_t pos = GetU32(p, 12);
  if (GetU32(p, 16) != c.block_count || GetU64(p, 20) != kv_a ||
      GetU64(p, 28) != conv_f || GetU64(p, 36) != ssm_f ||
      GetU64(p, 44) != c.vocab_size) {
    return fail("raon1: snapshot dimensions do not match this model");
  }
  if (bytes.size() != SnapshotBytesAt(pos)) {
    return fail("raon1: snapshot size does not match its position");
  }
  DevState& st = *static_cast<DevState*>(state);
  if (pos > st.max_ctx) {
    return fail("raon1: snapshot position exceeds the state context");
  }
  std::size_t off = kRaonSnapshotHeaderBytes;
  const std::size_t tok_bytes =
      static_cast<std::size_t>(pos) * sizeof(std::int32_t);
  tokens.assign(reinterpret_cast<const std::int32_t*>(p + off),
                reinterpret_cast<const std::int32_t*>(p + off) + pos);
  off += tok_bytes;
  const std::size_t logit_bytes =
      static_cast<std::size_t>(c.vocab_size) * sizeof(float);
  logits.assign(reinterpret_cast<const float*>(p + off),
                reinterpret_cast<const float*>(p + off) + c.vocab_size);
  off += logit_bytes;
  for (std::uint32_t il = 0; il < c.block_count; ++il) {
    if (c.IsMla(il)) {
      continue;
    }
    const std::size_t conv_bytes = conv_f * sizeof(float);
    const std::size_t ssm_bytes = ssm_f * sizeof(float);
    if (hipMemcpy(st.conv[il], p + off, conv_bytes, hipMemcpyHostToDevice) !=
        hipSuccess) {
      return fail_hip("raon1: restoring the RDA conv history");
    }
    off += conv_bytes;
    if (hipMemcpy(st.ssm[il], p + off, ssm_bytes, hipMemcpyHostToDevice) !=
        hipSuccess) {
      return fail_hip("raon1: restoring the RDA delta state");
    }
    off += ssm_bytes;
  }
  for (std::uint32_t il = 0; il < c.block_count; ++il) {
    if (!c.IsMla(il)) {
      continue;
    }
    const std::size_t rows_bytes =
        static_cast<std::size_t>(pos) * kv_a * sizeof(float);
    if (rows_bytes > 0 && hipMemcpy(st.mla_cache[il], p + off, rows_bytes,
                                    hipMemcpyHostToDevice) != hipSuccess) {
      return fail_hip("raon1: restoring the MLA latent rows");
    }
    off += rows_bytes;
  }
  if (off != bytes.size()) {
    return fail("raon1: snapshot parsing did not consume its payload");
  }
  // The recurrent state is a complete summary, so rows past the restored
  // position are never read back; the MLA cache rows there stay stale,
  // exactly like the speculative target's RestoreState.
  st.pos = pos;
  return true;
}

bool Model::Step(std::int32_t token, void* state, std::span<float> logits,
                 std::string* error_msg) {
  if (!impl_ || !impl_->backends_ready || state == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: Step on an unloaded model or null state";
    }
    return false;
  }
  Impl& m = *impl_;
  const Config& c = m.config;
  DevState& st = *static_cast<DevState*>(state);
  if (st.pos >= st.max_ctx) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: context length exceeded";
    }
    return false;
  }
  if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: token id out of vocabulary";
    }
    return false;
  }
  if (logits.size() != c.vocab_size) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: logits span is not vocabulary sized";
    }
    return false;
  }
  const bool tracing = static_cast<bool>(m.trace);
  const Trace& tr = m.trace;
  const std::uint32_t common = static_cast<std::uint32_t>(-1);
  hipStream_t s = nullptr;

  // SUPERROC_RAON1_VERIFY_PROFILE=1: the batched pass's device-synced section
  // times, for the same sections in ONE decode step (the verify chunk is
  // compared per row against this). One sync per mark; unset, no-op.
  const char* profile_env = std::getenv("SUPERROC_RAON1_VERIFY_PROFILE");
  const bool profile = profile_env != nullptr && profile_env[0] == '1';
  double profile_section_ms[static_cast<int>(ProfileSection::kCount)] = {};
  double profile_start_ms = 0.0;
  double profile_last_ms = 0.0;
  const auto mark = [&](ProfileSection section) {
    if (!profile) {
      return;
    }
    (void)hipStreamSynchronize(s);
    const double now = SteadyMilliseconds();
    profile_section_ms[static_cast<int>(section)] += now - profile_last_ms;
    profile_last_ms = now;
  };
  if (profile) {
    (void)hipStreamSynchronize(s);
    profile_start_ms = profile_last_ms = SteadyMilliseconds();
  }

  const std::size_t H = c.hidden_size;
  const std::size_t hc = c.hc_count;
  const std::size_t inner = c.KdaInnerSize();
  const std::size_t hd = c.kda_head_dim;
  const std::size_t heads = c.num_heads;
  const std::size_t ff_dense = c.feed_forward_length;
  const std::size_t ff_expert = c.expert_ffn_length;
  const std::size_t ff_shared = c.SharedFfnLength();
  const std::size_t used = c.expert_used_count;
  const std::size_t kvl = c.kv_lora_rank;
  const std::size_t rot = c.rotary_dim;
  const std::size_t kv_a_dim = kvl + rot;
  const std::size_t mix = c.HcMixDim();

  const int tok = static_cast<int>(token);
  if (hipMemcpy(st.tokid, &tok, sizeof(int), hipMemcpyHostToDevice) !=
      hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("raon1: uploading the token id");
    }
    return false;
  }
  if (m.w.token_embd.type == GgmlType::kQ4_K) {
    // The ling3 embedding row has no Q4_K decode; the row goes through
    // the qwen sub16 decoder instead.
    rk::embedding_row_q4k(m.w.token_embd.p, static_cast<int>(H), st.tokid, 1,
                          st.emb, s);
  } else {
    ::ling3::ops_embedding_row(static_cast<int>(m.w.token_embd.type),
                               m.w.token_embd.p, static_cast<int>(H),
                               static_cast<int>(c.vocab_size), st.tokid, 1,
                               st.emb, s);
  }
  m.Emit(tr, common, "inp_embd", st.emb, H, s);
  rk::repeat_streams(st.emb, st.streams_a, static_cast<int>(hc),
                     static_cast<int>(H), 1, s);
  mark(ProfileSection::kEmbed);

  float* streams = st.streams_a;
  float* streams_out = st.streams_b;

  // The speculative target's taps: the residual entering each registered
  // block, for this token (one row).
  st.capture.clear();
  const bool capture = st.capture_enabled && !st.capture_layers.empty();
  const std::size_t capture_width = st.capture_layers.size() * hc * H;
  if (capture) {
    st.capture.assign(capture_width, 0.0F);
  }

  const ::ling3::KdaShape ksh = [&] {
    ::ling3::KdaShape sh;
    sh.n_head = static_cast<int>(heads);
    sh.head_dim = static_cast<int>(hd);
    sh.d_conv = static_cast<int>(c.ssm_conv_kernel);
    return sh;
  }();
  ::ling3::KdaScalars ksc;
  ksc.gate_lower_bound = c.kda_gate_lower_bound;
  ksc.rms_eps = c.rms_eps;
  ksc.l2_eps = 1e-6F;
  ksc.qk_scale = 0.0F;
  ksc.gate_negate = 1;

  ::ling3::MlaShape msh;
  msh.n_embd = static_cast<int>(H);
  msh.n_head = static_cast<int>(heads);
  msh.head_k = static_cast<int>(c.key_length_mla);
  msh.head_v = static_cast<int>(c.value_length_mla);
  msh.nope = static_cast<int>(c.MlaQkNopeDim());
  msh.rot = static_cast<int>(rot);
  msh.kv = static_cast<int>(kvl);
  ::ling3::MlaScalars msc;
  msc.rms_eps = c.latent_norm_eps;
  msc.kq_scale = 0.0F;

  for (std::uint32_t il = 0; il < c.block_count; ++il) {
    const DevLayer& l = m.w.layers[il];

    // ---- attention hyper-connection ----
    if (!m.Gemv(l.hc_attn.fn, streams, st.mixes_in,
                static_cast<std::uint32_t>(mix),
                static_cast<std::uint32_t>(hc * H), s)) {
      break;
    }
    rk::hc_pre(streams, st.mixes_in, l.hc_attn.base.p, l.hc_attn.scale.p,
               m.w.helmert, static_cast<int>(hc), static_cast<int>(mix),
               static_cast<int>(hc * H), c.hc_eps, c.hc_magnitude, st.mixes,
               st.pre, st.post, st.comb, 1, s);
    m.Emit(tr, il, "hc_mixes", st.mixes, mix, s);
    m.Emit(tr, il, "hc_comb", st.comb, hc * hc, s);
    m.Emit(tr, il, "hc_pre", st.pre, hc, s);
    m.Emit(tr, il, "hc_post", st.post, hc, s);
    rk::mix_streams(streams, st.pre, st.cur, static_cast<int>(hc),
                    static_cast<int>(H), 1, s);
    ::ling3::ops_rms_norm(st.cur, l.attn_norm.p, st.cur, static_cast<int>(H), 1,
                          c.rms_eps, s);
    m.Emit(tr, il, "attn_norm", st.cur, H, s);
    mark(ProfileSection::kHc);

    if (l.mla) {
      const DevMla& dm = l.mla_w;
      if (!m.Gemv(dm.wq_a, st.cur, st.q_a,
                  static_cast<std::uint32_t>(c.q_lora_rank),
                  static_cast<std::uint32_t>(H), s)) {
        break;
      }
      ::ling3::ops_rms_norm(st.q_a, dm.q_a_norm.p, st.q_a,
                            static_cast<int>(c.q_lora_rank), 1,
                            c.latent_norm_eps, s);
      m.Emit(tr, il, "mla_q_norm", st.q_a, c.q_lora_rank, s);
      if (!m.Gemv(dm.wq_b, st.q_a, st.q_all,
                  static_cast<std::uint32_t>(c.MlaQOutDim()),
                  static_cast<std::uint32_t>(c.q_lora_rank), s)) {
        break;
      }
      if (!m.Gemv(dm.wkv_a_mqa, st.cur, st.kv,
                  static_cast<std::uint32_t>(kv_a_dim),
                  static_cast<std::uint32_t>(H), s)) {
        break;
      }
      mark(ProfileSection::kMlaProj);
      ::ling3::MlaWeights mw;
      mw.wk_b = static_cast<const float*>(dm.wk_b.p);
      mw.wv_b = static_cast<const float*>(dm.wv_b.p);
      mw.kv_a_norm = dm.kv_a_norm.p;
      ::ling3::mla_latent_norm(msh, msc, mw, st.kv, 1, 1,
                               static_cast<std::int64_t>(kv_a_dim),
                               static_cast<std::int64_t>(kv_a_dim), s);
      m.Emit(tr, il, "mla_kv_norm", st.kv, kvl, s);
      ::ling3::MlaCache cache;
      cache.kv = st.mla_cache[il];
      cache.s_pos = static_cast<std::int64_t>(kv_a_dim);
      cache.s_seq = static_cast<std::int64_t>(kv_a_dim) *
                    static_cast<std::int64_t>(st.max_ctx);
      cache.max_pos = static_cast<int>(st.max_ctx);
      const int n_pos = static_cast<int>(st.pos) + 1;
      ::ling3::mla_cache_append(msh, cache, st.kv, 1,
                                static_cast<std::int64_t>(kv_a_dim), 1, n_pos,
                                s);
      ::ling3::MlaInputs in;
      in.q = ::ling3::make_view(st.q_all, static_cast<int>(c.MlaQOutDim()), 1);
      in.kv_a = ::ling3::make_view(st.kv, static_cast<int>(kv_a_dim), 1);
      in.gate = ::ling3::make_view(st.dummy_gate, static_cast<int>(heads), 1);
      in.n_tokens = 1;
      in.n_seqs = 1;
      const ::ling3::View attn_out_view =
          ::ling3::make_view(st.attn_out, static_cast<int>(c.MlaOutDim()), 1);
      // With the absorb path and SUPERROC_RAON1_MLA_WIDE=1 the decode partial
      // runs ling3's all-heads kernel (one workgroup per slice, all 40 heads;
      // values within ~1e-6 relative of the head-shared kernel's, not
      // byte-identical), and WIDE_TARGET (when non-zero) picks the slice
      // instead of the 120-workgroup default.
      const bool wide_req = MlaAbsorbEnabled() && MlaWideEnabled();
      const int wide_target = wide_req ? MlaWideTarget() : 0;
      int sk_slice = ::ling3::mla_splitk_slice_auto(n_pos, kMlaSplitkTargetWg);
      if (wide_req && wide_target > 0) {
        sk_slice = ::ling3::mla_splitk_slice_auto(n_pos, wide_target);
      }
      const bool sk_fits =
          (n_pos + sk_slice - 1) / sk_slice <= ::ling3::kMlaSplitkMaxSlices;
      // The absorb arm: its own transposed weight copies, a batched q
      // absorption, the split-K partials on the precomputed absorbed q, the
      // latent reduce and the batched output de-absorption.
      const bool absorb = MlaAbsorbEnabled() && sk_fits &&
                          st.mla_sk_q != nullptr && st.mla_sk_m != nullptr &&
                          st.mla_sk_l != nullptr && st.mla_sk_acc != nullptr &&
                          st.mla_abs_lat != nullptr &&
                          st.mla_abs_inv != nullptr &&
                          dm.wk_b_abs.p != nullptr && dm.wv_b_abs.p != nullptr;
      if ((MlaSplitkEnabled() || absorb) && st.mla_sk_q != nullptr &&
          st.mla_sk_m != nullptr && st.mla_sk_l != nullptr &&
          st.mla_sk_acc != nullptr && sk_fits) {
        if (absorb) {
          rk::mla_absorb_q(dm.wk_b_abs.p, dm.wk_b_abs.type == GgmlType::kBF16,
                           st.q_all, st.mla_sk_q, static_cast<int>(heads),
                           static_cast<int>(c.MlaQkNopeDim()),
                           static_cast<int>(kvl),
                           static_cast<int>(c.key_length_mla),
                           static_cast<int>(c.MlaQOutDim()), 1, s);
          mw.wk_b = nullptr;
          mw.wk_bT = nullptr;
          mw.wv_b = nullptr;
          mw.wv_bT = nullptr;
        }
        ::ling3::mla_attn_splitk(
            msh, msc, mw, cache, n_pos, in, attn_out_view, st.mla_sk_q,
            st.mla_sk_m, st.mla_sk_l, st.mla_sk_acc, sk_slice, 2, s,
            /*wo_qs=*/nullptr, /*wo_ds=*/nullptr,
            /*q_abs_pre=*/absorb ? st.mla_sk_q : nullptr,
            /*lat_out=*/absorb ? st.mla_abs_lat : nullptr,
            /*inv_out=*/absorb ? st.mla_abs_inv : nullptr,
            /*wide_heads=*/absorb && wide_req && sk_fits ? 1 : 0);
        if (absorb) {
          rk::mla_absorb_out(dm.wv_b_abs.p, dm.wv_b_abs.type == GgmlType::kBF16,
                             st.mla_abs_lat, st.mla_abs_inv, st.dummy_gate,
                             st.attn_out, static_cast<int>(heads),
                             static_cast<int>(c.value_length_mla),
                             static_cast<int>(kvl), 1,
                             static_cast<std::int64_t>(c.MlaOutDim()),
                             static_cast<std::int64_t>(c.MlaOutDim()), s,
                             MlaAbsorbOutUnroll());
        }
      } else {
        ::ling3::mla_attn(msh, msc, mw, cache, n_pos, in, attn_out_view,
                          st.scores, s);
      }
      m.Emit(tr, il, "mla_attn_out", st.attn_out, c.MlaOutDim(), s);
      mark(ProfileSection::kMlaAttn);
      if (!m.Gemv(dm.wqkv_gate, st.cur, st.mla_gate,
                  static_cast<std::uint32_t>(c.MlaOutDim()),
                  static_cast<std::uint32_t>(H), s)) {
        break;
      }
      mark(ProfileSection::kMlaProj);
      qh::LaunchInkling2SigmoidMul(st.attn_out, st.mla_gate,
                                   static_cast<std::uint32_t>(c.MlaOutDim()),
                                   s);
      m.Emit(tr, il, "mla_gated", st.attn_out, c.MlaOutDim(), s);
      mark(ProfileSection::kMlaAttn);
      if (!m.Gemv(dm.wo, st.attn_out, st.branch, static_cast<std::uint32_t>(H),
                  static_cast<std::uint32_t>(c.MlaOutDim()), s)) {
        break;
      }
      mark(ProfileSection::kMlaProj);
    } else {
      const DevRda& dr = l.rda;
      ::ling3::KdaWeights kw;
      kw.conv_wq = static_cast<const float*>(dr.conv_q.p);
      kw.conv_wk = static_cast<const float*>(dr.conv_k.p);
      kw.conv_wv = static_cast<const float*>(dr.conv_v.p);
      kw.a_exp = dr.a.p;
      kw.dt_bias = dr.dt_bias.p;
      kw.o_norm = dr.o_norm.p;
      const int n = static_cast<int>(inner);

      // q/k/v projection (one stack, three segments), then the causal conv
      // + SiLU with state carry.
      if (!m.Gemv(dr.wqkv, st.cur, st.proj,
                  static_cast<std::uint32_t>(3 * inner),
                  static_cast<std::uint32_t>(H), s)) {
        break;
      }
      mark(ProfileSection::kDeltaProj);
      ::ling3::kda_conv_silu(ksh, kw.conv_wq, ::ling3::make_view(st.proj, n, 1),
                             ::ling3::make_view(st.q, n, 1), st.conv[il], 0, 1,
                             1, s);
      m.Emit(tr, il, "rda_q_conv", st.q, inner, s);
      ::ling3::kda_conv_silu(
          ksh, kw.conv_wk, ::ling3::make_view(st.proj + inner, n, 1),
          ::ling3::make_view(st.k, n, 1), st.conv[il], 1, 1, 1, s);
      m.Emit(tr, il, "rda_k_conv", st.k, inner, s);
      ::ling3::kda_conv_silu(
          ksh, kw.conv_wv, ::ling3::make_view(st.proj + 2 * inner, n, 1),
          ::ling3::make_view(st.v, n, 1), st.conv[il], 2, 1, 1, s);
      m.Emit(tr, il, "rda_v_conv", st.v, inner, s);
      mark(ProfileSection::kDeltaMisc);

      // f_a | beta | rda in one projection, then the erase/write ratio on V
      // and the decay gate. The step always reads the exact tensors, whatever
      // the prompt pass does.
      if (!m.Gemv(dr.w_fbr, st.cur, st.fbr,
                  static_cast<std::uint32_t>(c.ssm_time_step_rank + 2 * heads),
                  static_cast<std::uint32_t>(H), s)) {
        break;
      }
      mark(ProfileSection::kDeltaProj);
      if (!m.Gemv(dr.w_f_b, st.f_a, st.f, static_cast<std::uint32_t>(inner),
                  static_cast<std::uint32_t>(c.ssm_time_step_rank), s)) {
        break;
      }
      mark(ProfileSection::kDeltaProj);
      rk::d5_vfac_apply(st.v, st.beta_raw, st.delta, static_cast<int>(heads),
                        static_cast<int>(hd), n, 1, s);
      m.Emit(tr, il, "rda_v_scaled", st.v, inner, s);
      mark(ProfileSection::kDeltaMisc);
      ::ling3::kda_gate_beta(
          ksh, ksc, kw, ::ling3::make_view(st.f, n, 1),
          ::ling3::make_view(st.beta_raw, static_cast<int>(heads), 1),
          ::ling3::make_view(st.g1, n, 1),
          ::ling3::make_view(st.beta_sig, static_cast<int>(heads), 1), 1, 1, s);
      m.Emit(tr, il, "rda_g1", st.g1, inner, s);
      m.Emit(tr, il, "rda_beta", st.beta_sig, heads, s);

      ::ling3::kda_l2_norm(ksh, 1e-6F, ::ling3::make_view(st.q, n, 1),
                           ::ling3::make_view(st.q, n, 1), 1, 1, s);
      ::ling3::kda_l2_norm(ksh, 1e-6F, ::ling3::make_view(st.k, n, 1),
                           ::ling3::make_view(st.k, n, 1), 1, 1, s);
      mark(ProfileSection::kDeltaMisc);
      if (!m.Gemv(dr.w_g, st.cur, st.g2, static_cast<std::uint32_t>(inner),
                  static_cast<std::uint32_t>(H), s)) {
        break;
      }
      mark(ProfileSection::kDeltaProj);
      ::ling3::kda_scan(
          ksh, ksc, ::ling3::make_view(st.q, n, 1),
          ::ling3::make_view(st.k, n, 1), ::ling3::make_view(st.v, n, 1),
          ::ling3::make_view(st.g1, n, 1),
          ::ling3::make_view(st.beta_sig, static_cast<int>(heads), 1),
          ::ling3::make_view(st.o, n, 1), st.ssm[il], 1, 1, s);
      m.Emit(tr, il, "rda_scan_out", st.o, inner, s);
      mark(ProfileSection::kDeltaScan);
      m.Emit(tr, il, "rda_g2", st.g2, inner, s);
      if (tracing) {
        // Diagnostic only: the pre-gate normalisation of the scan output,
        // which kda_out_norm_gate fuses. Same arithmetic (ops_rms_norm).
        ::ling3::ops_rms_norm(st.o, kw.o_norm, st.o_trace, static_cast<int>(hd),
                              static_cast<int>(heads), c.rms_eps, s);
        m.Emit(tr, il, "rda_normed", st.o_trace, inner, s);
      }
      ::ling3::kda_out_norm_gate(ksh, ksc, kw, ::ling3::make_view(st.o, n, 1),
                                 ::ling3::make_view(st.g2, n, 1),
                                 ::ling3::make_view(st.o_gated, n, 1), 1, 1, s);
      mark(ProfileSection::kDeltaMisc);
      if (!m.Gemv(dr.wo, st.o_gated, st.branch, static_cast<std::uint32_t>(H),
                  static_cast<std::uint32_t>(inner), s)) {
        break;
      }
      mark(ProfileSection::kDeltaProj);
      m.Emit(tr, il, "rda_out", st.branch, H, s);
    }

    // ---- attention hyper-connection out ----
    rk::hc_post(streams, st.comb, st.post, st.branch, streams_out,
                static_cast<int>(hc), static_cast<int>(H), 1, s);
    std::swap(streams, streams_out);
    m.Emit(tr, il, "hc_attn_out", streams, hc * H, s);
    mark(ProfileSection::kHc);

    // ---- FFN hyper-connection + pre-norm ----
    if (!m.Gemv(l.hc_ffn.fn, streams, st.mixes_in,
                static_cast<std::uint32_t>(mix),
                static_cast<std::uint32_t>(hc * H), s)) {
      break;
    }
    rk::hc_pre(streams, st.mixes_in, l.hc_ffn.base.p, l.hc_ffn.scale.p,
               m.w.helmert, static_cast<int>(hc), static_cast<int>(mix),
               static_cast<int>(hc * H), c.hc_eps, c.hc_magnitude, st.mixes,
               st.pre, st.post, st.comb, 1, s);
    m.Emit(tr, il, "hc_mixes", st.mixes, mix, s);
    m.Emit(tr, il, "hc_comb", st.comb, hc * hc, s);
    m.Emit(tr, il, "hc_pre", st.pre, hc, s);
    m.Emit(tr, il, "hc_post", st.post, hc, s);
    rk::mix_streams(streams, st.pre, st.cur, static_cast<int>(hc),
                    static_cast<int>(H), 1, s);
    ::ling3::ops_rms_norm(st.cur, l.ffn_norm.p, st.cur, static_cast<int>(H), 1,
                          c.rms_eps, s);
    m.Emit(tr, il, "ffn_norm", st.cur, H, s);
    mark(ProfileSection::kHc);

    if (il < c.leading_dense_block_count) {
      const DevFfn& f = l.dense;
      const std::size_t ff = ff_dense;
      if (!m.Gemv(f.gate_up, st.cur, st.gu, static_cast<std::uint32_t>(2 * ff),
                  static_cast<std::uint32_t>(H), s)) {
        break;
      }
      mark(ProfileSection::kDense);
      qh::LaunchInkling2Situ(st.gu, st.mid, 1, static_cast<std::uint32_t>(ff),
                             c.situ_beta, c.situ_linear_beta, s);
      m.Emit(tr, il, "ffn_up", st.gu + ff, ff, s);
      m.Emit(tr, il, "ffn_gate", st.gu, ff, s);
      m.Emit(tr, il, "ffn_situ", st.mid, ff, s);
      mark(ProfileSection::kDense);
      if (!m.Gemv(f.down, st.mid, st.branch, static_cast<std::uint32_t>(H),
                  static_cast<std::uint32_t>(ff), s)) {
        break;
      }
      m.Emit(tr, il, "ffn_out", st.branch, H, s);
      mark(ProfileSection::kDense);
    } else {
      const DevMoe& mo = l.moe;
      const std::size_t E = c.expert_count;
      const std::size_t K = used;
      const std::size_t ff = ff_expert;

      // Router: fused sigmoid + selection bias top-k, unbiased weights.
      try {
        qh::LaunchInkling2MoeRouteFused(
            st.cur, static_cast<const float*>(mo.gate_inp.p), mo.probs_bias.p,
            st.ids, st.router_w, static_cast<std::uint32_t>(H),
            static_cast<std::uint32_t>(E), static_cast<std::uint32_t>(K), 1.0F,
            Config::kExpertWeightsNormEps, s);
      } catch (const std::exception& e) {
        if (error_msg != nullptr) {
          *error_msg = std::string("raon1: router: ") + e.what();
        }
        return false;
      }
      mark(ProfileSection::kRouter);
      if (tracing) {
        if (!m.Gemv(mo.gate_inp, st.cur, st.moe_logits,
                    static_cast<std::uint32_t>(E),
                    static_cast<std::uint32_t>(H), s)) {
          break;
        }
        m.Emit(tr, il, "ffn_moe_logits", st.moe_logits, E, s);
        const float* prob = nullptr;
        const float* sel = nullptr;
        qh::Inkling2RouterFusedScorePtrs(&prob, &sel);
        if (prob != nullptr) {
          m.Emit(tr, il, "ffn_moe_probs", prob, E, s);
        }
        if (sel != nullptr) {
          m.Emit(tr, il, "ffn_moe_probs_biased", sel, E, s);
        }
        std::vector<int> ids_host(K);
        std::vector<float> w_host(K);
        if (hipMemcpy(ids_host.data(), st.ids, K * sizeof(int),
                      hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(w_host.data(), st.router_w, K * sizeof(float),
                      hipMemcpyDeviceToHost) == hipSuccess) {
          std::vector<float> idsf(K);
          for (std::size_t j = 0; j < K; ++j) {
            idsf[j] = static_cast<float>(ids_host[j]);
          }
          tr(il, "ffn_moe_topk", idsf.data(), K);
        }
      }

      if (mo.gate_up_exps.type == GgmlType::kQ8_0) {
        rk::gateup_experts_q8(mo.gate_up_exps.p, st.cur, st.ids, st.gu,
                              static_cast<int>(K), static_cast<int>(ff),
                              static_cast<int>(H), s);
      } else {
        rk::gateup_experts_q4k(mo.gate_up_exps.p, st.cur, st.ids, st.gu,
                               static_cast<int>(K), static_cast<int>(ff),
                               static_cast<int>(H), s);
      }
      qh::LaunchInkling2Situ(st.gu, st.mid, static_cast<std::uint32_t>(K),
                             static_cast<std::uint32_t>(ff), c.situ_beta,
                             c.situ_linear_beta, s);
      if (mo.down_exps.type == GgmlType::kQ8_0) {
        qh::LaunchInkling2ExpertQ8(
            mo.down_exps.p, st.mid, st.ids, st.moe_down,
            static_cast<std::uint32_t>(K), static_cast<std::uint32_t>(H),
            static_cast<std::uint32_t>(ff), static_cast<std::size_t>(ff), s);
      } else {
        rk::down_experts_q5_0(mo.down_exps.p, st.mid, st.ids, st.moe_down,
                              static_cast<int>(K), static_cast<int>(H),
                              static_cast<int>(ff), s);
      }

      if (tracing) {
        std::vector<int> ids_host(K);
        std::vector<float> w_host(K);
        if (hipMemcpy(ids_host.data(), st.ids, K * sizeof(int),
                      hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(w_host.data(), st.router_w, K * sizeof(float),
                      hipMemcpyDeviceToHost) == hipSuccess) {
          for (std::size_t j = 0; j < K; ++j) {
            char name[48];
            std::snprintf(name, sizeof(name), "ffn_moe_gate_e%d", ids_host[j]);
            m.Emit(tr, il, name, st.gu + j * 2 * ff, ff, s);
            std::snprintf(name, sizeof(name), "ffn_moe_up_e%d", ids_host[j]);
            m.Emit(tr, il, name, st.gu + j * 2 * ff + ff, ff, s);
            std::snprintf(name, sizeof(name), "ffn_moe_situ_e%d", ids_host[j]);
            m.Emit(tr, il, name, st.mid + j * ff, ff, s);
            std::snprintf(name, sizeof(name), "ffn_moe_down_e%d", ids_host[j]);
            m.Emit(tr, il, name, st.moe_down + j * H, H, s);
          }
          m.Emit(tr, il, "ffn_moe_gate", st.gu + (K - 1) * 2 * ff, ff, s);
          m.Emit(tr, il, "ffn_moe_up", st.gu + (K - 1) * 2 * ff + ff, ff, s);
          std::vector<float> weighted(H);
          if (hipMemcpy(weighted.data(), st.moe_down + (K - 1) * H,
                        H * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess) {
            for (std::size_t i = 0; i < H; ++i) {
              weighted[i] *= w_host[K - 1];
            }
            tr(il, "ffn_moe_down", weighted.data(), H);
          }
        }
      }
      qh::LaunchInkling2MoeSum(st.moe_down, st.router_w, st.branch,
                               static_cast<std::uint32_t>(K),
                               static_cast<std::uint32_t>(H), s);
      m.Emit(tr, il, "ffn_moe_out", st.branch, H, s);
      mark(ProfileSection::kMoe);

      // Shared expert: a dense SiTU FFN added unweighted.
      const DevFfn& sh = mo.shared;
      const std::size_t fs = ff_shared;
      if (!m.Gemv(sh.gate_up, st.cur, st.gu, static_cast<std::uint32_t>(2 * fs),
                  static_cast<std::uint32_t>(H), s)) {
        break;
      }
      qh::LaunchInkling2Situ(st.gu, st.mid, 1, static_cast<std::uint32_t>(fs),
                             c.situ_beta, c.situ_linear_beta, s);
      m.Emit(tr, il, "ffn_up", st.gu + fs, fs, s);
      m.Emit(tr, il, "ffn_gate", st.gu, fs, s);
      m.Emit(tr, il, "ffn_situ", st.mid, fs, s);
      if (!m.Gemv(sh.down, st.mid, st.down_out, static_cast<std::uint32_t>(H),
                  static_cast<std::uint32_t>(fs), s)) {
        break;
      }
      m.Emit(tr, il, "ffn_out", st.down_out, H, s);
      ::ling3::ops_residual_add(st.branch, st.down_out, st.branch,
                                static_cast<int>(H), 1, s);
      mark(ProfileSection::kShared);
    }

    rk::hc_post(streams, st.comb, st.post, st.branch, streams_out,
                static_cast<int>(hc), static_cast<int>(H), 1, s);
    std::swap(streams, streams_out);
    m.Emit(tr, il, "l_out", streams, hc * H, s);
    mark(ProfileSection::kHc);

    // A capture tap is the residual leaving block `il`, i.e. the layer output
    // of the id the loader stores (GGUF layer-input N normalizes to N - 1).
    // The fork's `t_layer_inp[N]` is this same tensor for tap id N - 1.
    if (capture) {
      for (std::size_t tap = 0; tap < st.capture_layers.size(); ++tap) {
        if (st.capture_layers[tap] != il) {
          continue;
        }
        if (hipMemcpy(st.capture.data() + tap * hc * H, streams,
                      hc * H * sizeof(float),
                      hipMemcpyDeviceToHost) != hipSuccess) {
          if (error_msg != nullptr) {
            *error_msg = HipError("raon1: capturing a target feature row");
          }
          return false;
        }
      }
      mark(ProfileSection::kCapture);
    }
  }

  if (m.failed) {
    if (error_msg != nullptr) {
      *error_msg = m.failure;
    }
    m.failed = false;
    return false;
  }

  // The head reads the mean of the streams.
  rk::stream_mean(streams, st.tail, static_cast<int>(hc), static_cast<int>(H),
                  1, s);
  m.Emit(tr, common, "result_norm_input", st.tail, H, s);
  ::ling3::ops_rms_norm(st.tail, m.w.output_norm.p, st.tail,
                        static_cast<int>(H), 1, c.rms_eps, s);
  m.Emit(tr, common, "result_norm", st.tail, H, s);
  if (!m.Gemv(m.w.output, st.tail, st.logits,
              static_cast<std::uint32_t>(c.vocab_size),
              static_cast<std::uint32_t>(H), s)) {
    if (error_msg != nullptr) {
      *error_msg = m.failure;
    }
    m.failed = false;
    return false;
  }
  m.Emit(tr, common, "result_output", st.logits, c.vocab_size, s);
  if (hipMemcpy(logits.data(), st.logits, c.vocab_size * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("raon1: copying the logits back");
    }
    return false;
  }
  mark(ProfileSection::kHead);

  if (profile) {
    (void)hipStreamSynchronize(s);
    const double total_ms = SteadyMilliseconds() - profile_start_ms;
    double measured_ms = 0.0;
    for (const double ms : profile_section_ms) {
      measured_ms += ms;
    }
    std::printf("STEP_PROFILE total_ms %.3f", total_ms);
    for (int sec = 0; sec < static_cast<int>(ProfileSection::kCount); ++sec) {
      std::printf(" %s_ms %.3f", kProfileSectionNames[sec],
                  profile_section_ms[sec]);
    }
    std::printf(" rest_ms %.3f\n", total_ms - measured_ms);
    std::fflush(stdout);
  }

  ++st.pos;
  return true;
}

// ---------------------------------------------------------------------------
// The batched prompt pass.
// ---------------------------------------------------------------------------
bool Model::Impl::EnsureBatch(DevState& st, const Config& c) {
  if (st.batch != nullptr) {
    return st.batch->ok;
  }
  auto b = std::make_unique<BatchBufs>();
  const std::uint32_t cap = PrefillChunkTokens();
  b->chunk_tokens = cap;
  const std::size_t H = c.hidden_size;
  const std::size_t hc = c.hc_count;
  const std::size_t inner = c.KdaInnerSize();
  const std::size_t heads = c.num_heads;
  const std::size_t used = c.expert_used_count;
  const std::size_t ff_max =
      std::max({static_cast<std::size_t>(c.feed_forward_length),
                static_cast<std::size_t>(c.SharedFfnLength()),
                used * static_cast<std::size_t>(c.expert_ffn_length)});
  const std::size_t ff_e = c.expert_ffn_length;
  const std::size_t slots = static_cast<std::size_t>(cap) * used;
  const std::size_t kv_a = c.kv_lora_rank + c.rotary_dim;

  b->tokid = static_cast<int*>(b->Raw(cap * sizeof(int)));
  b->ids = static_cast<int*>(b->Raw(slots * sizeof(int)));
  b->router_w = static_cast<float*>(b->Raw(slots * sizeof(float)));
  b->router_scores = b->F(static_cast<std::size_t>(cap) * c.expert_count);
  b->offsets = static_cast<int*>(b->Raw((c.expert_count + 1) * sizeof(int)));
  b->slot_pos = static_cast<int*>(b->Raw(slots * sizeof(int)));
  b->slot_tok = static_cast<int*>(b->Raw(slots * sizeof(int)));

  b->emb = b->F(cap * H);
  b->streams_a = b->F(cap * hc * H);
  b->streams_b = b->F(cap * hc * H);
  b->cur = b->F(cap * H);
  b->tail = b->F(cap * H);
  b->branch = b->F(cap * H);
  b->mixes_in = b->F(cap * c.HcMixDim());
  b->mixes = b->F(cap * c.HcMixDim());
  b->pre = b->F(cap * hc);
  b->post = b->F(cap * hc);
  b->comb = b->F(cap * hc * hc);

  b->proj = b->F(cap * 3 * inner);
  b->q = b->F(cap * inner);
  b->k = b->F(cap * inner);
  b->v = b->F(cap * inner);
  b->fbr = b->F(cap * (c.ssm_time_step_rank + 2 * heads));
  b->fa = b->F(cap * c.ssm_time_step_rank);
  b->beta_raw = b->F(cap * heads);
  b->delta = b->F(cap * heads);
  b->f = b->F(cap * inner);
  b->g1 = b->F(cap * inner);
  b->beta_sig = b->F(cap * heads);
  b->g2 = b->F(cap * inner);
  b->o = b->F(cap * inner);
  b->o_gated = b->F(cap * inner);

  b->q_a = b->F(cap * c.q_lora_rank);
  b->q_all = b->F(cap * c.MlaQOutDim());
  b->kv = b->F(cap * kv_a);
  b->attn_out = b->F(cap * c.MlaOutDim());
  b->mla_gate = b->F(cap * c.MlaOutDim());
  b->gate100 = b->F(cap * heads);

  b->gu = b->F(cap * 2 * ff_max);
  b->mid = b->F(cap * ff_max);
  b->down_out = b->F(cap * H);
  b->xg = b->F(slots * H);
  b->gu_e = b->F(slots * 2 * ff_e);
  b->mid_e = b->F(slots * ff_e);
  b->yd = b->F(slots * H);

  b->norm_rows = b->F(kMlaTokBatch * H);
  b->logits_rows = b->F(kMlaTokBatch * c.vocab_size);

  if (!b->ok || b->tokid == nullptr || b->ids == nullptr ||
      b->router_w == nullptr || b->router_scores == nullptr ||
      b->offsets == nullptr || b->slot_pos == nullptr ||
      b->slot_tok == nullptr) {
    return false;
  }
  // The attention gate bypass for every row of a chunk (sigmoid(100) == 1).
  {
    std::vector<float> ones(cap * heads, 100.0F);
    if (!DevCopy(b->gate100, ones.data(), ones.size() * sizeof(float))) {
      return false;
    }
  }
  st.batch = b.release();
  return true;
}

bool Model::Impl::EnsureSmallM(DevState& st) {
  BatchBufs& b = *st.batch;
  if (b.mla_part_acc != nullptr) {
    return true;
  }
  const Config& c = config;
  const std::size_t heads = c.num_heads;
  const std::size_t kv = c.kv_lora_rank;
  // The kernel clamps every launch to kMlaSplitkMaxSlices slices. The fixed
  // 1024-position slice would only need ceil(max_ctx / 1024), but the wide
  // path's slice target (SUPERROC_RAON1_MLA_WIDE_TARGET) may pick a much
  // shorter slice, so the partials always hold the full slot cap.
  const std::size_t slices =
      static_cast<std::size_t>(::ling3::kMlaSplitkMaxSlices);
  const std::size_t rows = static_cast<std::size_t>(kMlaSplitkRows);
  b.mla_q_abs = b.F(rows * heads * kv);
  b.mla_part_m = b.F(rows * heads * slices);
  b.mla_part_l = b.F(rows * heads * slices);
  b.mla_part_acc = b.F(rows * heads * slices * kv);
  if (MlaAbsorbEnabled()) {
    b.mla_abs_lat = b.F(rows * heads * kv);
    b.mla_abs_inv = b.F(rows * heads);
  }
  return b.mla_q_abs != nullptr && b.mla_part_m != nullptr &&
         b.mla_part_l != nullptr && b.mla_part_acc != nullptr &&
         (!MlaAbsorbEnabled() ||
          (b.mla_abs_lat != nullptr && b.mla_abs_inv != nullptr));
}

bool Model::Impl::DumpMoeRouted(const char* path, std::uint32_t layer,
                                const float* dev, int rows, int width) {
  if (path == nullptr || dev == nullptr || rows <= 0 || width <= 0) {
    return false;
  }
  if (hipDeviceSynchronize() != hipSuccess) {
    return false;
  }
  const std::size_t bytes = static_cast<std::size_t>(rows) *
                            static_cast<std::size_t>(width) * sizeof(float);
  std::vector<float> host(bytes / sizeof(float));
  if (hipMemcpy(host.data(), dev, bytes, hipMemcpyDeviceToHost) != hipSuccess) {
    return false;
  }
  FILE* f = std::fopen(path, "ab");
  if (f == nullptr) {
    return false;
  }
  const std::uint32_t head[2] = {layer, static_cast<std::uint32_t>(rows)};
  bool ok = std::fwrite(head, sizeof(head), 1, f) == 1;
  if (ok) {
    ok = std::fwrite(host.data(), bytes, 1, f) == 1;
  }
  ok = (std::fclose(f) == 0) && ok;
  return ok;
}

bool Model::Impl::PrefillChunk(const std::int32_t* tokens, std::uint32_t n,
                               DevState& st, std::span<float> logits,
                               float* all_logits_chunk, std::string* error_msg,
                               bool prompt_pass) {
  const auto fail = [&](const std::string& msg) {
    if (error_msg != nullptr) {
      *error_msg = msg;
    }
    return false;
  };
  const auto fail_m = [&]() {
    const std::string msg = failure;
    failed = false;
    return fail(msg);
  };
  const Config& c = config;
  BatchBufs& b = *st.batch;
  hipStream_t s = nullptr;
  const int N = static_cast<int>(n);

  const std::size_t H = c.hidden_size;
  const std::size_t hc = c.hc_count;
  const std::size_t inner = c.KdaInnerSize();
  const std::size_t hd = c.kda_head_dim;
  const std::size_t heads = c.num_heads;
  const std::size_t used = c.expert_used_count;
  const std::size_t kvl = c.kv_lora_rank;
  const std::size_t rot = c.rotary_dim;
  const std::size_t kv_a_dim = kvl + rot;
  const std::size_t mix = c.HcMixDim();
  const std::size_t ff_dense = c.feed_forward_length;
  const std::size_t ff_expert = c.expert_ffn_length;
  const std::size_t ff_shared = c.SharedFfnLength();
  const std::size_t fbr_row = c.ssm_time_step_rank + 2 * heads;
  const std::size_t rank = c.ssm_time_step_rank;
  const std::uint32_t pos0 = st.pos;
  const int n_pos = static_cast<int>(pos0) + N;

  // The speculative target's taps for every row of this chunk: appended
  // row-major after the earlier chunks of the same Prefill call.
  const bool capture = st.capture_enabled && !st.capture_layers.empty();
  const std::size_t capture_width = st.capture_layers.size() * hc * H;
  const std::size_t capture_base = capture ? st.capture.size() : 0;
  if (capture) {
    st.capture.resize(
        capture_base + static_cast<std::size_t>(N) * capture_width, 0.0F);
  }

  // SUPERROC_RAON1_VERIFY_SMALLM=1 routes a small chunk (at most
  // kVerifySmallMRows rows: the speculative verify and commit passes) through
  // the decode step's kernels instead of the prompt pass's:
  //   - the F32 projections (the hyper-connection mixes and the delta
  //     low-rank pair) run qh::LaunchGEMV once per row (the decode step's
  //     FastGEMVBlockKernel);
  //   - the gated-MLA attention runs ling3::mla_attn_splitk_m.
  // Unset keeps the batched pass exactly.
  const char* smallm_env = std::getenv("SUPERROC_RAON1_VERIFY_SMALLM");
  // The split-K scratch holds kMlaSplitkMaxSlices slices; the m-row call is
  // clamped to that, the single-row call is not, so a context that would need
  // more slices (max_ctx > 192 * 1024) keeps the batched pass.
  const bool smallm_slices_fit =
      ::ling3::mla_splitk_slices(st.max_ctx) <=
      static_cast<std::size_t>(::ling3::kMlaSplitkMaxSlices);
  const bool smallm = smallm_env != nullptr && smallm_env[0] == '1' &&
                      n <= kVerifySmallMRows && smallm_slices_fit;
  // The Q6_K / Q8_0 projections of the same chunk: the measured default is
  // the batched qwen GEMM (it reads each weight once for every row, the
  // per-row GEMV once per row); 1 forces the decode GEMV per row for the
  // A/B measurement.
  const char* smallm_gemv_env =
      std::getenv("SUPERROC_RAON1_VERIFY_SMALLM_GEMV");
  const bool smallm_gemv =
      smallm_gemv_env != nullptr && smallm_gemv_env[0] == '1';
  // SUPERROC_RAON1_MLA_WIDE=1 (with SMALLM) routes the m-row verify attention
  // through ling3's all-heads-in-one-workgroup partial (Raon's 40 heads x 8
  // lanes = 320 threads; grouped kernel otherwise). The optional
  // SUPERROC_RAON1_MLA_WIDE_TARGET=N picks the split-K slice so the partial
  // launch has about N workgroups (k_slices * m); 0 keeps the decode path's
  // fixed 1024-position slice. Both unset: the previous behavior exactly.
  const bool mla_wide = MlaWideEnabled();
  const int mla_wide_target = mla_wide ? MlaWideTarget() : 0;

  // A projection y [batch][M] = x [batch][K] . t[M][K]^T: the small-m path's
  // per-row decode GEMV where it applies, the batched GEMM otherwise.
  const auto proj = [&](const DevTensor& t, const float* x, float* y,
                        std::uint32_t batch, std::uint32_t M, std::uint32_t K) {
    if (smallm && (t.type == GgmlType::kF32 ||
                   (smallm_gemv && (t.type == GgmlType::kQ8_0 ||
                                    t.type == GgmlType::kQ6_K)))) {
      for (std::uint32_t r = 0; r < batch; ++r) {
        if (!Gemv(t, x + static_cast<std::size_t>(r) * K,
                  y + static_cast<std::size_t>(r) * M, M, K, s)) {
          return false;
        }
      }
      return true;
    }
    return Gemm(t, t.p, x, y, batch, M, K, s);
  };

  // The dense grouped route's one-group call (SUPERROC_RAON1_PF_DENSE_GRP=1):
  // the same projection signature as proj, plus the site name and layer for
  // the shadow log. Unset: the exact GEMM, exactly as proj runs it.
  const auto dgrp = [&](const DevTensor& t, const float* x, float* y,
                        std::uint32_t batch, std::uint32_t M, std::uint32_t K,
                        const char* site, std::uint32_t il) {
    return DenseGrouped(t, x, y, b, batch, M, K, s, site, il);
  };

  // SUPERROC_RAON1_VERIFY_PROFILE=1: device-synced section times of this
  // chunk. Every mark waits for the stream, so the host launch latency
  // up to the mark belongs to the section; unset, every mark is a no-op.
  const char* profile_env = std::getenv("SUPERROC_RAON1_VERIFY_PROFILE");
  const bool profile = profile_env != nullptr && profile_env[0] == '1';
  double profile_section_ms[static_cast<int>(ProfileSection::kCount)] = {};
  double profile_start_ms = 0.0;
  double profile_last_ms = 0.0;
  const auto mark = [&](ProfileSection section) {
    if (!profile) {
      return;
    }
    (void)hipStreamSynchronize(s);
    const double now = SteadyMilliseconds();
    profile_section_ms[static_cast<int>(section)] += now - profile_last_ms;
    profile_last_ms = now;
  };
  if (profile) {
    (void)hipStreamSynchronize(s);
    profile_start_ms = profile_last_ms = SteadyMilliseconds();
  }

  if (hipMemcpy(b.tokid, tokens, n * sizeof(int), hipMemcpyHostToDevice) !=
      hipSuccess) {
    return fail(HipError("raon1: uploading the chunk's token ids"));
  }
  if (w.token_embd.type == GgmlType::kQ4_K) {
    rk::embedding_row_q4k(w.token_embd.p, static_cast<int>(H), b.tokid, N,
                          b.emb, s);
  } else {
    ::ling3::ops_embedding_row(static_cast<int>(w.token_embd.type),
                               w.token_embd.p, static_cast<int>(H),
                               static_cast<int>(c.vocab_size), b.tokid, N,
                               b.emb, s);
  }
  rk::repeat_streams(b.emb, b.streams_a, static_cast<int>(hc),
                     static_cast<int>(H), N, s);
  float* streams = b.streams_a;
  float* streams_out = b.streams_b;

  const ::ling3::KdaShape ksh = [&] {
    ::ling3::KdaShape sh;
    sh.n_head = static_cast<int>(heads);
    sh.head_dim = static_cast<int>(hd);
    sh.d_conv = static_cast<int>(c.ssm_conv_kernel);
    return sh;
  }();
  ::ling3::KdaScalars ksc;
  ksc.gate_lower_bound = c.kda_gate_lower_bound;
  ksc.rms_eps = c.rms_eps;
  ksc.l2_eps = 1e-6F;
  ksc.qk_scale = 0.0F;
  ksc.gate_negate = 1;

  ::ling3::MlaShape msh;
  msh.n_embd = static_cast<int>(H);
  msh.n_head = static_cast<int>(heads);
  msh.head_k = static_cast<int>(c.key_length_mla);
  msh.head_v = static_cast<int>(c.value_length_mla);
  msh.nope = static_cast<int>(c.MlaQkNopeDim());
  msh.rot = static_cast<int>(rot);
  msh.kv = static_cast<int>(kvl);
  ::ling3::MlaScalars msc;
  msc.rms_eps = c.latent_norm_eps;
  msc.kq_scale = 0.0F;

  // Attention score scratch for one sub-batch of rows.
  if (!b.EnsureScores(static_cast<std::size_t>(kMlaTokBatch) * heads *
                      static_cast<std::size_t>(n_pos))) {
    return fail("raon1: allocating the prompt-pass attention scratch");
  }
  // The WMMA prefill attention's f16 staging, only when one of those switches
  // is on; it is sized to the cache's position cap so a prompt pass allocates
  // it once. The fused path reuses k16/vt.
  if ((MlaW2Enabled() || MlaFwEnabled()) &&
      !b.EnsureMlaW2(static_cast<int>(st.max_ctx), static_cast<int>(kv_a_dim),
                     static_cast<int>(kvl))) {
    return fail("raon1: allocating the WMMA prefill attention staging");
  }
  // The fused flash path's own buffers, only when its switch is on.
  if (MlaFwEnabled() &&
      !b.EnsureMlaFw(static_cast<std::size_t>(kPrefillChunk) * heads,
                     static_cast<std::size_t>(kPrefillChunk),
                     static_cast<int>(kv_a_dim), static_cast<int>(kvl),
                     static_cast<int>(heads),
                     static_cast<int>(c.MlaQkNopeDim()))) {
    return fail("raon1: allocating the fused flash attention staging");
  }
  // Embedding + token upload + scratch setup measured together.
  mark(ProfileSection::kEmbed);

  for (std::uint32_t il = 0; il < c.block_count; ++il) {
    const DevLayer& l = w.layers[il];

    // ---- attention hyper-connection ----
    if (!proj(l.hc_attn.fn, streams, b.mixes_in, n,
              static_cast<std::uint32_t>(mix),
              static_cast<std::uint32_t>(hc * H))) {
      return fail_m();
    }
    rk::hc_pre(streams, b.mixes_in, l.hc_attn.base.p, l.hc_attn.scale.p,
               w.helmert, static_cast<int>(hc), static_cast<int>(mix),
               static_cast<int>(hc * H), c.hc_eps, c.hc_magnitude, b.mixes,
               b.pre, b.post, b.comb, N, s);
    rk::mix_streams(streams, b.pre, b.cur, static_cast<int>(hc),
                    static_cast<int>(H), N, s);
    ::ling3::ops_rms_norm(b.cur, l.attn_norm.p, b.cur, static_cast<int>(H), N,
                          c.rms_eps, s);
    // The residual is rewritten in place: no staged tiles can hold it now.
    b.DenseQ8Reset();
    mark(ProfileSection::kHc);

    if (l.mla) {
      const DevMla& dm = l.mla_w;
      // The loader validates exact dims (weights.cpp Get), so wq_a /
      // wkv_a_mqa rows are q_lora_rank / kv_a_dim whenever the model
      // loads; this checks the stack itself. Prompt pass only: the
      // verify/commit chunks keep the two-launch form.
      const bool merged = prompt_pass && PrefillDenseMerge() &&
                          dm.wqa_kva.p != nullptr &&
                          dm.wqa_kva.rows == dm.wq_a.rows + dm.wkv_a_mqa.rows;
      if (merged) {
        // One grouped GEMM over the stacked rows, then split into q_a /
        // kv (the bench holds this bit-identical to two launches).
        const std::uint32_t r1 = static_cast<std::uint32_t>(dm.wq_a.rows);
        const std::uint32_t r2 = static_cast<std::uint32_t>(dm.wkv_a_mqa.rows);
        if (!b.EnsureQaKv(static_cast<std::size_t>(b.chunk_tokens) *
                          (r1 + r2))) {
          return fail_m();
        }
        if (!dgrp(dm.wqa_kva, b.cur, b.qa_kv, n, r1 + r2,
                  static_cast<std::uint32_t>(H), "attn:wqa_kva", il)) {
          return fail_m();
        }
        if (hipMemcpy2DAsync(b.q_a, r1 * sizeof(float), b.qa_kv,
                             (r1 + r2) * sizeof(float), r1 * sizeof(float), N,
                             hipMemcpyDeviceToDevice, s) != hipSuccess ||
            hipMemcpy2DAsync(b.kv, r2 * sizeof(float), b.qa_kv + r1,
                             (r1 + r2) * sizeof(float), r2 * sizeof(float), N,
                             hipMemcpyDeviceToDevice, s) != hipSuccess) {
          return fail_m();
        }
      } else {
        if (!dgrp(dm.wq_a, b.cur, b.q_a, n,
                  static_cast<std::uint32_t>(c.q_lora_rank),
                  static_cast<std::uint32_t>(H), "attn:wq_a", il)) {
          return fail_m();
        }
        if (!dgrp(dm.wkv_a_mqa, b.cur, b.kv, n,
                  static_cast<std::uint32_t>(kv_a_dim),
                  static_cast<std::uint32_t>(H), "attn:wkv_a", il)) {
          return fail_m();
        }
      }
      ::ling3::ops_rms_norm(b.q_a, dm.q_a_norm.p, b.q_a,
                            static_cast<int>(c.q_lora_rank), N,
                            c.latent_norm_eps, s);
      if (!dgrp(dm.wq_b, b.q_a, b.q_all, n,
                static_cast<std::uint32_t>(c.MlaQOutDim()),
                static_cast<std::uint32_t>(c.q_lora_rank), "attn:wq_b", il)) {
        return fail_m();
      }
      mark(ProfileSection::kMlaProj);
      ::ling3::MlaWeights mw;
      mw.wk_b = static_cast<const float*>(dm.wk_b.p);
      mw.wv_b = static_cast<const float*>(dm.wv_b.p);
      mw.kv_a_norm = dm.kv_a_norm.p;
      ::ling3::mla_latent_norm(msh, msc, mw, b.kv, N, 1,
                               static_cast<std::int64_t>(kv_a_dim),
                               static_cast<std::int64_t>(kv_a_dim) * N, s);
      ::ling3::MlaCache cache;
      cache.kv = st.mla_cache[il];
      cache.s_pos = static_cast<std::int64_t>(kv_a_dim);
      cache.s_seq = static_cast<std::int64_t>(kv_a_dim) *
                    static_cast<std::int64_t>(st.max_ctx);
      cache.max_pos = static_cast<int>(st.max_ctx);
      ::ling3::mla_cache_append(msh, cache, b.kv, N,
                                static_cast<std::int64_t>(kv_a_dim), 1, n_pos,
                                s);
      ::ling3::MlaInputs in;
      in.q = ::ling3::make_view(b.q_all, static_cast<int>(c.MlaQOutDim()), N);
      in.kv_a = ::ling3::make_view(b.kv, static_cast<int>(kv_a_dim), N);
      in.gate = ::ling3::make_view(b.gate100, static_cast<int>(heads), N);
      in.n_tokens = N;
      in.n_seqs = 1;
      if (smallm) {
        // The decode path's split-K attention, kMlaSplitkRows rows at a
        // time (ling3::mla_attn_splitk_m; the rows sit at consecutive
        // positions and the kernel's per-row causal rule matches this
        // chunk's). Each call's n_pos is its last row's position.
        if (!EnsureSmallM(st)) {
          return fail("raon1: allocating the small-m attention scratch");
        }
        // The absorb arm: one batched q absorption for the chunk's rows,
        // the split-K partials on it, the latent reduce, then one batched
        // output de-absorption that reads wv_b once for all rows.
        const bool absorb = MlaAbsorbEnabled() && b.mla_abs_lat != nullptr &&
                            b.mla_abs_inv != nullptr &&
                            dm.wk_b_abs.p != nullptr &&
                            dm.wv_b_abs.p != nullptr;
        // Two chunks of at most 4 when 4 < N <= 8 (3+2, 3+3, 4+3, 4+4), so
        // every chunk of a verify pass (N >= 2) takes the m-row kernel; only
        // the commit pass's single row goes through the single-row entry.
        const int chunk = N <= kMlaSplitkRows ? N : (N + 1) / 2;
        for (int tb = 0; tb < N; tb += chunk) {
          const int mc = N - tb < chunk ? N - tb : chunk;
          ::ling3::MlaInputs sin;
          sin.q = ::ling3::make_view(
              b.q_all + static_cast<std::size_t>(tb) * c.MlaQOutDim(),
              static_cast<int>(c.MlaQOutDim()), mc);
          sin.kv_a =
              ::ling3::make_view(b.kv + static_cast<std::size_t>(tb) * kv_a_dim,
                                 static_cast<int>(kv_a_dim), mc);
          sin.gate = ::ling3::make_view(
              b.gate100 + static_cast<std::size_t>(tb) * heads,
              static_cast<int>(heads), mc);
          sin.n_tokens = mc;
          sin.n_seqs = 1;
          const int call_n_pos = n_pos - N + tb + mc;
          // The wide path's slice target: N workgroups for k_slices * m, so
          // k_slices ~ N / m (mla_splitk_slice_auto clamps the slice to
          // [64, 1024] and the slot cap, so the chosen k_slices can be
          // smaller than the target at short contexts).
          int slice_cap = ::ling3::kMlaSplitkSlice;
          if (mla_wide && mla_wide_target > 0) {
            const int target_slices =
                std::max(1, (mla_wide_target + mc - 1) / mc);
            slice_cap =
                ::ling3::mla_splitk_slice_auto(call_n_pos, target_slices);
          }
          if (absorb) {
            rk::mla_absorb_q(
                dm.wk_b_abs.p, dm.wk_b_abs.type == GgmlType::kBF16,
                b.q_all + static_cast<std::size_t>(tb) * c.MlaQOutDim(),
                b.mla_q_abs, static_cast<int>(heads),
                static_cast<int>(c.MlaQkNopeDim()), static_cast<int>(kvl),
                static_cast<int>(c.key_length_mla),
                static_cast<int>(c.MlaQOutDim()), mc, s);
            mw.wk_b = nullptr;
            mw.wk_bT = nullptr;
            mw.wv_b = nullptr;
            mw.wv_bT = nullptr;
          }
          ::ling3::mla_attn_splitk_m(
              msh, msc, mw, cache, call_n_pos, sin,
              ::ling3::make_view(
                  b.attn_out + static_cast<std::size_t>(tb) * c.MlaOutDim(),
                  static_cast<int>(c.MlaOutDim()), mc),
              mc, b.mla_q_abs, b.mla_part_m, b.mla_part_l, b.mla_part_acc,
              slice_cap, /*head_shared=*/2, s, mla_wide ? 1 : 0,
              /*q_abs_pre=*/
              absorb ? static_cast<const float*>(b.mla_q_abs) : nullptr,
              /*lat_out=*/absorb ? b.mla_abs_lat : nullptr,
              /*inv_out=*/absorb ? b.mla_abs_inv : nullptr);
          if (absorb) {
            rk::mla_absorb_out(
                dm.wv_b_abs.p, dm.wv_b_abs.type == GgmlType::kBF16,
                b.mla_abs_lat, b.mla_abs_inv,
                b.gate100 + static_cast<std::size_t>(tb) * heads,
                b.attn_out + static_cast<std::size_t>(tb) * c.MlaOutDim(),
                static_cast<int>(heads), static_cast<int>(c.value_length_mla),
                static_cast<int>(kvl), mc, static_cast<std::int64_t>(heads),
                static_cast<std::int64_t>(c.MlaOutDim()), s,
                MlaAbsorbOutUnroll());
          }
        }
      } else if (MlaFwEnabled() && b.fw.rows_cap > 0 &&
                 ::ling3::mla_w2_prep(msh, cache, n_pos, b.w2, s) &&
                 ::ling3::mla_fw_attn(
                     msh, msc, mw, n_pos, in,
                     ::ling3::make_view(b.attn_out,
                                        static_cast<int>(c.MlaOutDim()), N),
                     b.w2, b.fw, /*tok_base=*/0, /*tok_count=*/N,
                     /*chunk_tokens=*/N, s)) {
        // The fused WMMA flash kernel handled this chunk: one attention
        // launch, with the absorb and de-absorb as batched WMMA kernels
        // around it. Any audit refusal in the condition falls through to the
        // proven W2 / token paths below.
      } else if (MlaW2Enabled() && b.w2.cap > 0 &&
                 static_cast<int>(pos0) >= MlaW2Min() &&
                 ::ling3::mla_w2_prep(msh, cache, n_pos, b.w2, s)) {
        // The two-pass WMMA path (f16 staging, f32 accumulate): the same
        // arithmetic up to f16 rounding, not bit-identical. Sub-batches are
        // capped by kMlaW2Rows query rows (51 tokens x 40 heads = 2040); a
        // refused sub-batch falls back to the fp32 token kernel in place.
        const int per_tok = static_cast<int>(heads);
        int wb = per_tok > 0 ? ::ling3::kMlaW2Rows / per_tok : 1;
        if (wb > kMlaTokBatch) {
          wb = kMlaTokBatch;
        }
        if (wb < 1) {
          wb = 1;
        }
        for (int tb = 0; tb < N; tb += wb) {
          const int tc = N - tb < wb ? N - tb : wb;
          const auto oview = ::ling3::make_view(
              b.attn_out, static_cast<int>(c.MlaOutDim()), N);
          if (!::ling3::mla_w2_attn(msh, msc, mw, n_pos, in, oview, b.scores,
                                    b.w2, tb, tc, N, s)) {
            ::ling3::mla_attn_tok(msh, msc, mw, cache, n_pos, in, oview,
                                  b.scores, tb, tc, N, s);
          }
        }
      } else {
        // Token-parallel attention in sub-batches: the score scratch holds
        // tok_count * heads * n_pos floats.
        for (int tb = 0; tb < N; tb += kMlaTokBatch) {
          const int tc = N - tb < kMlaTokBatch ? N - tb : kMlaTokBatch;
          ::ling3::mla_attn_tok(
              msh, msc, mw, cache, n_pos, in,
              ::ling3::make_view(b.attn_out, static_cast<int>(c.MlaOutDim()),
                                 N),
              b.scores, tb, tc, N, s);
        }
      }
      mark(ProfileSection::kMlaAttn);
      if (!dgrp(dm.wqkv_gate, b.cur, b.mla_gate, n,
                static_cast<std::uint32_t>(c.MlaOutDim()),
                static_cast<std::uint32_t>(H), "attn:gate", il)) {
        return fail_m();
      }
      mark(ProfileSection::kMlaProj);
      qh::LaunchInkling2SigmoidMul(
          b.attn_out, b.mla_gate, static_cast<std::uint32_t>(N) * c.MlaOutDim(),
          s);
      mark(ProfileSection::kMlaAttn);
      if (!dgrp(dm.wo, b.attn_out, b.branch, n, static_cast<std::uint32_t>(H),
                static_cast<std::uint32_t>(c.MlaOutDim()), "attn:wo", il)) {
        return fail_m();
      }
      mark(ProfileSection::kMlaProj);
    } else {
      const DevRda& dr = l.rda;
      ::ling3::KdaWeights kw;
      kw.conv_wq = static_cast<const float*>(dr.conv_q.p);
      kw.conv_wk = static_cast<const float*>(dr.conv_k.p);
      kw.conv_wv = static_cast<const float*>(dr.conv_v.p);
      kw.a_exp = dr.a.p;
      kw.dt_bias = dr.dt_bias.p;
      kw.o_norm = dr.o_norm.p;
      const int nin = static_cast<int>(inner);

      // q | k | v in one projection, then the causal conv + SiLU per
      // stream over the chunk (state carried from and left for decode).
      if (!dgrp(dr.wqkv, b.cur, b.proj, n,
                static_cast<std::uint32_t>(3 * inner),
                static_cast<std::uint32_t>(H), "delta:wqkv", il)) {
        return fail_m();
      }
      mark(ProfileSection::kDeltaProj);
      for (int qkv = 0; qkv < 3; ++qkv) {
        ::ling3::ViewC vin;
        vin.p = b.proj + static_cast<std::size_t>(qkv) * inner;
        vin.s_tok = static_cast<std::int64_t>(3 * inner);
        vin.s_seq = static_cast<std::int64_t>(3 * inner) * N;
        float* out = qkv == 0 ? b.q : qkv == 1 ? b.k : b.v;
        ::ling3::kda_conv_silu(ksh,
                               qkv == 0   ? kw.conv_wq
                               : qkv == 1 ? kw.conv_wk
                                          : kw.conv_wv,
                               vin, ::ling3::make_view(out, nin, N),
                               st.conv[il], qkv, N, 1, s);
      }
      mark(ProfileSection::kDeltaMisc);

      // f_a | beta | rda in one projection, the low-rank decay f, then the
      // erase/write ratio on V and the decay gate. Only the prompt pass reads
      // the Q8 copies; the verify/commit chunks keep their own route.
      const bool use_q8 = prompt_pass && PrefillF32Q8() != 0 &&
                          dr.w_fbr_q8.p != nullptr && dr.w_f_b_q8.p != nullptr;
      const DevTensor& w_fbr = use_q8 ? dr.w_fbr_q8 : dr.w_fbr;
      const DevTensor& w_f_b = use_q8 ? dr.w_f_b_q8 : dr.w_f_b;
      if (use_q8 ? !dgrp(w_fbr, b.cur, b.fbr, n,
                         static_cast<std::uint32_t>(fbr_row),
                         static_cast<std::uint32_t>(H), "delta:w_fbr", il)
                 : !proj(w_fbr, b.cur, b.fbr, n,
                         static_cast<std::uint32_t>(fbr_row),
                         static_cast<std::uint32_t>(H))) {
        return fail_m();
      }
      mark(ProfileSection::kDeltaProj);
      // The f gemm and the per-token decay kernels read dense rows, so the
      // three parts of the merged projection are split out first (the
      // decode step's f_a / beta / rda aliases, one row per launch there).
      {
        const std::size_t src_pitch = fbr_row * sizeof(float);
        const std::size_t part_bytes = rank * sizeof(float);
        const std::size_t head_bytes = heads * sizeof(float);
        if (hipMemcpy2DAsync(b.fa, part_bytes, b.fbr, src_pitch, part_bytes, N,
                             hipMemcpyDeviceToDevice, s) != hipSuccess ||
            hipMemcpy2DAsync(b.beta_raw, head_bytes, b.fbr + rank, src_pitch,
                             head_bytes, N, hipMemcpyDeviceToDevice,
                             s) != hipSuccess ||
            hipMemcpy2DAsync(b.delta, head_bytes, b.fbr + rank + heads,
                             src_pitch, head_bytes, N, hipMemcpyDeviceToDevice,
                             s) != hipSuccess) {
          return fail(HipError("raon1: splitting the decay-gate projection"));
        }
      }
      mark(ProfileSection::kDeltaMisc);
      if (use_q8 ? !dgrp(w_f_b, b.fa, b.f, n, static_cast<std::uint32_t>(inner),
                         static_cast<std::uint32_t>(rank), "delta:w_f_b", il)
                 : !proj(w_f_b, b.fa, b.f, n, static_cast<std::uint32_t>(inner),
                         static_cast<std::uint32_t>(rank))) {
        return fail_m();
      }
      mark(ProfileSection::kDeltaProj);
      rk::d5_vfac_apply(b.v, b.beta_raw, b.delta, static_cast<int>(heads),
                        static_cast<int>(hd), nin, N, s);
      mark(ProfileSection::kDeltaMisc);
      ::ling3::kda_gate_beta(
          ksh, ksc, kw, ::ling3::make_view(b.f, nin, N),
          ::ling3::make_view(b.beta_raw, static_cast<int>(heads), N),
          ::ling3::make_view(b.g1, nin, N),
          ::ling3::make_view(b.beta_sig, static_cast<int>(heads), N), N, 1, s,
          PrefillDelta2());
      ::ling3::kda_l2_norm(ksh, 1e-6F, ::ling3::make_view(b.q, nin, N),
                           ::ling3::make_view(b.q, nin, N), N, 1, s);
      ::ling3::kda_l2_norm(ksh, 1e-6F, ::ling3::make_view(b.k, nin, N),
                           ::ling3::make_view(b.k, nin, N), N, 1, s);
      mark(ProfileSection::kDeltaMisc);
      if (!dgrp(dr.w_g, b.cur, b.g2, n, static_cast<std::uint32_t>(inner),
                static_cast<std::uint32_t>(H), "delta:w_g", il)) {
        return fail_m();
      }
      mark(ProfileSection::kDeltaProj);
      if (PrefillDelta2()) {
        // b.g1 holds eg (the gate wrote expf above); the lane-spread scan
        // reads it instead of g1.
        ::ling3::kda_scan2(
            0, ksh, ksc, ::ling3::make_view(b.q, nin, N),
            ::ling3::make_view(b.k, nin, N), ::ling3::make_view(b.g1, nin, N),
            ::ling3::make_view(b.v, nin, N),
            ::ling3::make_view(b.beta_sig, static_cast<int>(heads), N),
            ::ling3::make_view(b.o, nin, N), st.ssm[il], N, 1, s);
      } else {
        ::ling3::kda_scan(
            ksh, ksc, ::ling3::make_view(b.q, nin, N),
            ::ling3::make_view(b.k, nin, N), ::ling3::make_view(b.v, nin, N),
            ::ling3::make_view(b.g1, nin, N),
            ::ling3::make_view(b.beta_sig, static_cast<int>(heads), N),
            ::ling3::make_view(b.o, nin, N), st.ssm[il], N, 1, s);
      }
      mark(ProfileSection::kDeltaScan);
      ::ling3::kda_out_norm_gate(ksh, ksc, kw, ::ling3::make_view(b.o, nin, N),
                                 ::ling3::make_view(b.g2, nin, N),
                                 ::ling3::make_view(b.o_gated, nin, N), N, 1,
                                 s);
      mark(ProfileSection::kDeltaMisc);
      if (!dgrp(dr.wo, b.o_gated, b.branch, n, static_cast<std::uint32_t>(H),
                static_cast<std::uint32_t>(inner), "delta:wo", il)) {
        return fail_m();
      }
      mark(ProfileSection::kDeltaProj);
    }

    // ---- attention hyper-connection out ----
    rk::hc_post(streams, b.comb, b.post, b.branch, streams_out,
                static_cast<int>(hc), static_cast<int>(H), N, s);
    std::swap(streams, streams_out);
    mark(ProfileSection::kHc);

    // ---- FFN hyper-connection + pre-norm ----
    if (!proj(l.hc_ffn.fn, streams, b.mixes_in, n,
              static_cast<std::uint32_t>(mix),
              static_cast<std::uint32_t>(hc * H))) {
      return fail_m();
    }
    rk::hc_pre(streams, b.mixes_in, l.hc_ffn.base.p, l.hc_ffn.scale.p,
               w.helmert, static_cast<int>(hc), static_cast<int>(mix),
               static_cast<int>(hc * H), c.hc_eps, c.hc_magnitude, b.mixes,
               b.pre, b.post, b.comb, N, s);
    rk::mix_streams(streams, b.pre, b.cur, static_cast<int>(hc),
                    static_cast<int>(H), N, s);
    ::ling3::ops_rms_norm(b.cur, l.ffn_norm.p, b.cur, static_cast<int>(H), N,
                          c.rms_eps, s);
    // The residual rows the grouped projections stage are rewritten here
    // (the attention-normed rows the delta-rule wqkv / w_g read are gone).
    b.DenseQ8Reset();
    mark(ProfileSection::kHc);

    if (il < c.leading_dense_block_count) {
      const DevFfn& f = l.dense;
      if (!dgrp(f.gate_up, b.cur, b.gu, n,
                static_cast<std::uint32_t>(2 * ff_dense),
                static_cast<std::uint32_t>(H), "dense:gate_up", il)) {
        return fail_m();
      }
      mark(ProfileSection::kDense);
      qh::LaunchInkling2Situ(b.gu, b.mid, static_cast<std::uint32_t>(N),
                             static_cast<std::uint32_t>(ff_dense), c.situ_beta,
                             c.situ_linear_beta, s);
      mark(ProfileSection::kDense);
      if (!dgrp(f.down, b.mid, b.branch, n, static_cast<std::uint32_t>(H),
                static_cast<std::uint32_t>(ff_dense), "dense:down", il)) {
        return fail_m();
      }
      mark(ProfileSection::kDense);
    } else {
      const DevMoe& mo = l.moe;
      const std::size_t E = c.expert_count;
      const std::size_t K = used;
      const std::size_t ff = ff_expert;

      // Router: the fused sigmoid + bias top-k, unbiased weights. The
      // default dispatches the rows launcher eight rows at a time (its
      // bound), bit-identical to the per-token route; with
      // SUPERROC_RAON1_PF_ROUTER_BATCH=1 every row of the chunk runs in one
      // launch with the same per-row arithmetic (raon1_router_batch.hip);
      // with =2 the chunk's scores run as one multiply and one wave-per-row
      // top-k reads them (raon1_router_gemm.hip), same rule and weight
      // arithmetic on GEMM dots that agree to float noise.
      try {
        const int router_mode = rk::RouterBatchMode();
        if (router_mode == 2) {
          rk::router_gemm_topk_pass(
              b.cur, static_cast<const float*>(mo.gate_inp.p), mo.probs_bias.p,
              b.router_scores, b.ids, b.router_w, static_cast<std::uint32_t>(H),
              static_cast<std::uint32_t>(E), static_cast<std::uint32_t>(K),
              1.0F, Config::kExpertWeightsNormEps, n,
              static_cast<std::uint32_t>(H), static_cast<std::uint32_t>(K), s);
        } else if (router_mode == 1) {
          rk::router_batch(
              b.cur, static_cast<const float*>(mo.gate_inp.p), mo.probs_bias.p,
              b.ids, b.router_w, static_cast<std::uint32_t>(H),
              static_cast<std::uint32_t>(E), static_cast<std::uint32_t>(K),
              1.0F, Config::kExpertWeightsNormEps, n,
              static_cast<std::uint32_t>(H), static_cast<std::uint32_t>(K), s);
        } else {
          for (std::uint32_t g = 0; g < n; g += 8) {
            const std::uint32_t rows = n - g < 8 ? n - g : 8;
            qh::LaunchInkling2RouterFusedRows(
                b.cur + static_cast<std::size_t>(g) * H,
                static_cast<const float*>(mo.gate_inp.p), mo.probs_bias.p,
                b.ids + static_cast<std::size_t>(g) * K,
                b.router_w + static_cast<std::size_t>(g) * K,
                static_cast<std::uint32_t>(H), static_cast<std::uint32_t>(E),
                static_cast<std::uint32_t>(K), 1.0F,
                Config::kExpertWeightsNormEps, rows,
                static_cast<std::uint32_t>(H), static_cast<std::uint32_t>(K),
                s);
          }
        }
      } catch (const std::exception& e) {
        return fail(std::string("raon1: router: ") + e.what());
      }
      mark(ProfileSection::kRouter);
      // Diagnostic (SUPERROC_RAON1_ROUTER_DUMP): the ids and weights of
      // every MoE block of every chunk, for the off/on byte comparison.
      if (const char* rdump = rk::RouterDumpPath(); rdump != nullptr) {
        if (!rk::RouterDumpAppend(rdump, static_cast<std::uint32_t>(il), pos0,
                                  b.ids, b.router_w, n,
                                  static_cast<std::uint32_t>(K))) {
          return fail("raon1: writing the router dump");
        }
      }

      // The default route: group the slots by expert on the device, read the
      // group sizes back, and launch one exact-fp32 GEMM per expert. One
      // callable so the shadow diagnostic can run it beside the grouped
      // route on the same input.
      const auto run_exact_moe = [&]() -> bool {
        rk::moe_group(b.ids, N, static_cast<int>(K), static_cast<int>(E),
                      b.offsets, b.slot_pos, b.slot_tok, s);
        std::vector<int> hoff(E + 1);
        if (hipMemcpy(hoff.data(), b.offsets, (E + 1) * sizeof(int),
                      hipMemcpyDeviceToHost) != hipSuccess) {
          return fail(HipError("raon1: reading the expert groups"));
        }
        const std::uint32_t gu_rows = static_cast<std::uint32_t>(2 * ff);
        for (std::size_t e = 0; e < E; ++e) {
          const int ne = hoff[e + 1] - hoff[e];
          if (ne <= 0) {
            continue;
          }
          const std::size_t off = static_cast<std::size_t>(hoff[e]);
          const std::uint8_t* gu_w = mo.gate_up_exps.Expert(e);
          const std::uint8_t* down_w = mo.down_exps.Expert(e);
          rk::gather_rows(b.cur, static_cast<int>(H), b.slot_tok + off, ne,
                          b.xg + off * H, s);
          // gate | up of the expert's rows, straight into the SiTU layout.
          if (!Gemm(mo.gate_up_exps, gu_w, b.xg + off * H,
                    b.gu_e + off * 2 * ff, static_cast<std::uint32_t>(ne),
                    gu_rows, static_cast<std::uint32_t>(H), s)) {
            return fail_m();
          }
          qh::LaunchInkling2Situ(b.gu_e + off * 2 * ff, b.mid_e + off * ff,
                                 static_cast<std::uint32_t>(ne),
                                 static_cast<std::uint32_t>(ff), c.situ_beta,
                                 c.situ_linear_beta, s);
          if (mo.down_exps.type == GgmlType::kQ8_0) {
            if (!Gemm(mo.down_exps, down_w, b.mid_e + off * ff, b.yd + off * H,
                      static_cast<std::uint32_t>(ne),
                      static_cast<std::uint32_t>(H),
                      static_cast<std::uint32_t>(ff), s)) {
              return fail_m();
            }
          } else {
            rk::down_experts_q5_0_grouped(
                down_w, b.mid_e + off * ff, ne, static_cast<int>(H),
                static_cast<int>(ff), b.yd + off * H, s);
          }
        }
        // The router-weighted sum in slot order, as the decode step's MoeSum.
        rk::moe_sum_batch(b.yd, b.slot_pos, b.router_w, b.branch,
                          static_cast<int>(K), static_cast<int>(H), N, s);
        return true;
      };

      if (smallm && n <= kMoeRowwiseRows) {
        // The decode step's routed-MoE kernels, one row at a time, into the
        // grouped path's per-slot scratch (row r's slots at r * K):
        // rk::gateup_experts_q8 / _q4k (the step's engine.cpp:1897 / :1901),
        // qh::LaunchInkling2Situ (:1905), qh::LaunchInkling2ExpertQ8 /
        // rk::down_experts_q5_0 (:1909 / :1915) and
        // qh::LaunchInkling2MoeSum (:1951). Same arithmetic as the step, and
        // no moe_group offset copy or per-expert batched GEMM launch.
        for (std::uint32_t r = 0; r < n; ++r) {
          const std::size_t rr = r;
          float* gu_r = b.gu_e + rr * K * 2 * ff;
          float* mid_r = b.mid_e + rr * K * ff;
          float* down_r = b.yd + rr * K * H;
          if (mo.gate_up_exps.type == GgmlType::kQ8_0) {
            rk::gateup_experts_q8(mo.gate_up_exps.p, b.cur + rr * H,
                                  b.ids + rr * K, gu_r, static_cast<int>(K),
                                  static_cast<int>(ff), static_cast<int>(H), s);
          } else {
            rk::gateup_experts_q4k(mo.gate_up_exps.p, b.cur + rr * H,
                                   b.ids + rr * K, gu_r, static_cast<int>(K),
                                   static_cast<int>(ff), static_cast<int>(H),
                                   s);
          }
          qh::LaunchInkling2Situ(gu_r, mid_r, static_cast<std::uint32_t>(K),
                                 static_cast<std::uint32_t>(ff), c.situ_beta,
                                 c.situ_linear_beta, s);
          if (mo.down_exps.type == GgmlType::kQ8_0) {
            qh::LaunchInkling2ExpertQ8(mo.down_exps.p, mid_r, b.ids + rr * K,
                                       down_r, static_cast<std::uint32_t>(K),
                                       static_cast<std::uint32_t>(H),
                                       static_cast<std::uint32_t>(ff),
                                       static_cast<std::size_t>(ff), s);
          } else {
            rk::down_experts_q5_0(mo.down_exps.p, mid_r, b.ids + rr * K, down_r,
                                  static_cast<int>(K), static_cast<int>(H),
                                  static_cast<int>(ff), s);
          }
          qh::LaunchInkling2MoeSum(
              down_r, b.router_w + rr * K, b.branch + rr * H,
              static_cast<std::uint32_t>(K), static_cast<std::uint32_t>(H), s);
        }
      } else if (PrefillMoeGrouped()) {
        const bool gu_known = mo.gate_up_exps.type == GgmlType::kQ8_0 ||
                              mo.gate_up_exps.type == GgmlType::kQ4_K;
        const bool dn_known = mo.down_exps.type == GgmlType::kQ8_0 ||
                              mo.down_exps.type == GgmlType::kQ5_0;
        if (!gu_known || !dn_known) {
          static bool logged = false;
          if (!logged) {
            std::fprintf(stderr,
                         "raon1: grouped MoE: unsupported tensor types "
                         "gate_up %d down %d, keeping the exact path\n",
                         static_cast<int>(mo.gate_up_exps.type),
                         static_cast<int>(mo.down_exps.type));
            logged = true;
          }
          if (!run_exact_moe()) {
            return false;
          }
        } else {
          // Ling's grouped route: the chunk's slots are
          // sorted by expert ON THE DEVICE (one four-int header readback, no
          // per-expert launch), the gathered rows are quantised to the tiled
          // Q8_1 layout at the group-local 16-token tiles, and one grouped W8A8
          // WMMA GEMM per projection covers every expert of the chunk.
          //
          // Shadow diagnostic (SUPERROC_RAON1_MOE_DUMP_SHADOW=1 with the dump
          // path set, first chunk): the exact route runs first and its output
          // is what this block propagates and what the dump below records; the
          // grouped route then runs on the same input into scratch and its
          // record goes to <path>.grp. Both routes regroup the slots into the
          // same buffers, in order on the stream.
          const char* dump = MoeDumpPath();
          const bool shadow = dump != nullptr && pos0 == 0 && MoeDumpShadow();
          if (shadow && !run_exact_moe()) {
            return false;
          }
          float* sum_dst = b.branch;
          if (shadow) {
            if (b.moe_shadow == nullptr) {
              b.moe_shadow = b.F(static_cast<std::size_t>(b.chunk_tokens) * H);
            }
            if (b.moe_shadow == nullptr) {
              return fail_m();
            }
            sum_dst = b.moe_shadow;
          }
          const int slots_used = N * static_cast<int>(K);
          if (!b.EnsureMoeGroup(
                  static_cast<int>(E),
                  static_cast<int>(b.chunk_tokens) * static_cast<int>(K),
                  static_cast<int>(H), static_cast<int>(ff))) {
            return fail_m();
          }
          int hdr[LS1_HDR_WORDS] = {0, 0, 0, 0};
          const int grc = ling3_moe_group_batch(
              b.ids, b.router_w, /*rc_in=*/nullptr, N, static_cast<int>(K),
              static_cast<int>(K), static_cast<int>(E), kMoeGroupCap,
              b.slot_tok, b.moe_slot_w, b.slot_pos, b.grp_e, b.grp_off,
              b.grp_cnt, b.grp_zp, b.moe_slot_dest, b.grp_capacity, slots_used,
              hdr);
          if (grc != LING3_OK || hdr[LS1_HDR_STATUS] != LING3_OK) {
            return fail(
                "raon1: grouped MoE: the device sort refused the chunk");
          }
          const int n_groups = hdr[LS1_HDR_NGROUPS];
          const int tiles = hdr[LS1_HDR_TILES];
          if (n_groups <= 0 || tiles <= 0 || n_groups > b.grp_capacity ||
              tiles > b.grp_tiles_cap) {
            return fail(
                "raon1: grouped MoE: the group header is out of bounds");
          }
          if (ling3_wmma_quant(b.cur, b.slot_tok, b.moe_slot_dest, b.q8_act_gu,
                               slots_used, static_cast<int>(H)) != LING3_OK) {
            return fail("raon1: grouped MoE: gate|up activation quantisation");
          }
          const std::size_t gu_stride = static_cast<std::size_t>(
              mo.gate_up_exps.row_bytes * mo.gate_up_exps.rows);
          bool gu_ok = false;
          if (mo.gate_up_exps.type == GgmlType::kQ8_0) {
            gu_ok = rk::moe_grp_q8(
                mo.gate_up_exps.p, gu_stride, b.grp_e, b.grp_off, b.grp_cnt,
                b.grp_zp, n_groups, tiles, b.q8_act_gu, b.gu_e,
                static_cast<int>(H), static_cast<int>(2 * ff), s);
          } else {
            gu_ok = rk::moe_grp_q4k(
                mo.gate_up_exps.p, gu_stride, b.grp_e, b.grp_off, b.grp_cnt,
                b.grp_zp, n_groups, tiles, b.q8_act_gu, b.gu_e,
                static_cast<int>(H), static_cast<int>(2 * ff), s);
          }
          if (!gu_ok) {
            return fail_m();
          }
          qh::LaunchInkling2Situ(b.gu_e, b.mid_e,
                                 static_cast<std::uint32_t>(slots_used),
                                 static_cast<std::uint32_t>(ff), c.situ_beta,
                                 c.situ_linear_beta, s);
          if (ling3_wmma_quant(b.mid_e, /*x_rows=*/nullptr, b.moe_slot_dest,
                               b.q8_act_down, slots_used,
                               static_cast<int>(ff)) != LING3_OK) {
            return fail("raon1: grouped MoE: down activation quantisation");
          }
          const std::size_t dn_stride = static_cast<std::size_t>(
              mo.down_exps.row_bytes * mo.down_exps.rows);
          bool dn_ok = false;
          if (mo.down_exps.type == GgmlType::kQ8_0) {
            dn_ok = rk::moe_grp_q8(
                mo.down_exps.p, dn_stride, b.grp_e, b.grp_off, b.grp_cnt,
                b.grp_zp, n_groups, tiles, b.q8_act_down, b.yd,
                static_cast<int>(ff), static_cast<int>(H), s);
          } else {
            dn_ok = rk::moe_grp_q5_0(
                mo.down_exps.p, dn_stride, b.grp_e, b.grp_off, b.grp_cnt,
                b.grp_zp, n_groups, tiles, b.q8_act_down, b.yd,
                static_cast<int>(ff), static_cast<int>(H), s);
          }
          if (!dn_ok) {
            return fail_m();
          }
          // The router-weighted sum in slot order, as the decode step's MoeSum.
          rk::moe_sum_batch(b.yd, b.slot_pos, b.router_w, sum_dst,
                            static_cast<int>(K), static_cast<int>(H), N, s);
          if (shadow &&
              !DumpMoeRouted((std::string(dump) + ".grp").c_str(),
                             static_cast<std::uint32_t>(il), sum_dst,
                             static_cast<int>(N), static_cast<int>(H))) {
            return fail("raon1: writing the grouped MoE dump");
          }
        }
      } else {
        if (!run_exact_moe()) {
          return false;
        }
      }
      mark(ProfileSection::kMoe);

      // Diagnostic (SUPERROC_RAON1_MOE_DUMP): the routed-expert output of
      // each MoE block in the first prompt chunk, one record per block, for
      // the per-layer on/off comparison. Unset writes nothing.
      if (const char* dump = MoeDumpPath(); dump != nullptr && pos0 == 0) {
        if (!DumpMoeRouted(dump, static_cast<std::uint32_t>(il), b.branch, N,
                           static_cast<int>(H))) {
          return fail("raon1: writing the MoE dump");
        }
      }

      // Shared expert: a dense SiTU FFN added unweighted.
      const DevFfn& sh = mo.shared;
      const std::size_t fs = ff_shared;
      if (!dgrp(sh.gate_up, b.cur, b.gu, n, static_cast<std::uint32_t>(2 * fs),
                static_cast<std::uint32_t>(H), "shared:gate_up", il)) {
        return fail_m();
      }
      qh::LaunchInkling2Situ(b.gu, b.mid, static_cast<std::uint32_t>(N),
                             static_cast<std::uint32_t>(fs), c.situ_beta,
                             c.situ_linear_beta, s);
      if (!dgrp(sh.down, b.mid, b.down_out, n, static_cast<std::uint32_t>(H),
                static_cast<std::uint32_t>(fs), "shared:down", il)) {
        return fail_m();
      }
      ::ling3::ops_residual_add(b.branch, b.down_out, b.branch,
                                static_cast<int>(H), N, s);
      mark(ProfileSection::kShared);
    }

    rk::hc_post(streams, b.comb, b.post, b.branch, streams_out,
                static_cast<int>(hc), static_cast<int>(H), N, s);
    std::swap(streams, streams_out);
    mark(ProfileSection::kHc);

    // The residual leaving block `il` is the tap's layer output (see the
    // decode path's copy for the id convention).
    if (capture) {
      for (std::size_t tap = 0; tap < st.capture_layers.size(); ++tap) {
        if (st.capture_layers[tap] != il) {
          continue;
        }
        if (hipMemcpy2DAsync(st.capture.data() + capture_base + tap * hc * H,
                             capture_width * sizeof(float), streams,
                             hc * H * sizeof(float), hc * H * sizeof(float),
                             static_cast<std::size_t>(N), hipMemcpyDeviceToHost,
                             s) != hipSuccess) {
          return fail(HipError("raon1: capturing the target feature rows"));
        }
      }
      mark(ProfileSection::kCapture);
    }
  }

  if (failed) {
    return fail_m();
  }

  // Every position's logits when asked (scored by the perplexity tool): the
  // head over sub-batches of rows through the batched output GEMM.
  if (all_logits_chunk != nullptr) {
    const std::uint32_t V = static_cast<std::uint32_t>(c.vocab_size);
    for (std::uint32_t r0 = 0; r0 < n; r0 += kMlaTokBatch) {
      const std::uint32_t nr = n - r0 < static_cast<std::uint32_t>(kMlaTokBatch)
                                   ? n - r0
                                   : static_cast<std::uint32_t>(kMlaTokBatch);
      // The norm rows are rewritten every sub-batch under the same pointer,
      // so the grouped route's staged tiles must not carry over.
      b.DenseQ8Reset();
      rk::stream_mean(streams + static_cast<std::size_t>(r0) * hc * H,
                      b.norm_rows, static_cast<int>(hc), static_cast<int>(H),
                      static_cast<int>(nr), s);
      ::ling3::ops_rms_norm(b.norm_rows, w.output_norm.p, b.norm_rows,
                            static_cast<int>(H), static_cast<int>(nr),
                            c.rms_eps, s);
      if (!dgrp(w.output, b.norm_rows, b.logits_rows, nr, V,
                static_cast<std::uint32_t>(H), "head",
                static_cast<std::uint32_t>(c.block_count))) {
        return fail_m();
      }
      if (hipMemcpy(all_logits_chunk + static_cast<std::size_t>(r0) * V,
                    b.logits_rows,
                    static_cast<std::size_t>(nr) * V * sizeof(float),
                    hipMemcpyDeviceToHost) != hipSuccess) {
        return fail(HipError("raon1: copying the chunk's logits back"));
      }
    }
    mark(ProfileSection::kHead);
  }

  // The last row's logits through the decode head, so a greedy continuation
  // starts from the decode step's own numbers.
  rk::stream_mean(streams + static_cast<std::size_t>(N - 1) * hc * H, b.tail,
                  static_cast<int>(hc), static_cast<int>(H), 1, s);
  ::ling3::ops_rms_norm(b.tail, w.output_norm.p, b.tail, static_cast<int>(H), 1,
                        c.rms_eps, s);
  if (w.output.p == nullptr) {
    return fail("raon1: GEMV with an unbound tensor");
  }
  qh::LaunchGEMV(w.output.p, w.output.type, b.tail, b.logits_rows, c.vocab_size,
                 H, s);
  if (hipMemcpy(logits.data(), b.logits_rows, c.vocab_size * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    return fail(HipError("raon1: copying the logits back"));
  }
  mark(ProfileSection::kHead);

  if (profile) {
    (void)hipStreamSynchronize(s);
    const double total_ms = SteadyMilliseconds() - profile_start_ms;
    double measured_ms = 0.0;
    for (const double ms : profile_section_ms) {
      measured_ms += ms;
    }
    std::printf("VERIFY_PROFILE n %d total_ms %.3f", N, total_ms);
    for (int sec = 0; sec < static_cast<int>(ProfileSection::kCount); ++sec) {
      std::printf(" %s_ms %.3f", kProfileSectionNames[sec],
                  profile_section_ms[sec]);
    }
    std::printf(" rest_ms %.3f\n", total_ms - measured_ms);
    std::fflush(stdout);
  }

  st.pos = pos0 + n;
  return true;
}

bool Model::Prefill(std::span<const std::int32_t> tokens, void* state,
                    std::span<float> logits, std::span<float> all_logits,
                    std::string* error_msg, bool prompt_pass) {
  if (!impl_ || !impl_->backends_ready || state == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: Prefill on an unloaded model or null state";
    }
    return false;
  }
  Impl& m = *impl_;
  const Config& c = m.config;
  DevState& st = *static_cast<DevState*>(state);
  if (tokens.empty()) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: Prefill with no tokens";
    }
    return false;
  }
  if (static_cast<std::size_t>(st.pos) + tokens.size() > st.max_ctx) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: context length exceeded";
    }
    return false;
  }
  for (const std::int32_t t : tokens) {
    if (t < 0 || static_cast<std::uint32_t>(t) >= c.vocab_size) {
      if (error_msg != nullptr) {
        *error_msg = "raon1: token id out of vocabulary";
      }
      return false;
    }
  }
  if (logits.size() != c.vocab_size) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: logits span is not vocabulary sized";
    }
    return false;
  }
  if (!all_logits.empty() &&
      all_logits.size() != tokens.size() * c.vocab_size) {
    if (error_msg != nullptr) {
      *error_msg =
          "raon1: the all-position logits span is not tokens x vocabulary";
    }
    return false;
  }
  if (!m.EnsureBatch(st, c)) {
    if (error_msg != nullptr) {
      *error_msg = HipError("raon1: allocating the prompt-pass scratch");
    }
    return false;
  }
  // The hidden capture of this call starts empty; every chunk appends. The
  // capacity is reserved up front so a later chunk's resize never moves the
  // host buffer under an asynchronous capture copy.
  st.capture.clear();
  if (st.capture_enabled && !st.capture_layers.empty()) {
    st.capture.reserve(tokens.size() * st.capture_layers.size() * c.hc_count *
                       c.hidden_size);
  }
  const std::uint32_t chunk = st.batch->chunk_tokens;
  for (std::size_t off = 0; off < tokens.size(); off += chunk) {
    const std::size_t left = tokens.size() - off;
    const std::uint32_t n =
        static_cast<std::uint32_t>(left < chunk ? left : chunk);
    float* all =
        all_logits.empty() ? nullptr : all_logits.data() + off * c.vocab_size;
    if (!m.PrefillChunk(tokens.data() + off, n, st, logits, all, error_msg,
                        prompt_pass)) {
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Session.
// ---------------------------------------------------------------------------
Session::Session(std::shared_ptr<Model> model, std::uint32_t max_context)
    : model_(std::move(model)), max_context_(max_context) {
  if (model_) {
    logits_.assign(model_->config().vocab_size, 0.0F);
  }
}

Session::~Session() {
  if (model_ && state_ != nullptr) {
    model_->DestroyState(state_);
  }
}

std::shared_ptr<Session> Model::CreateSession(core::SessionMode /*mode*/,
                                              std::uint32_t max_context,
                                              std::string* error_msg) {
  if (!impl_ || !impl_->backends_ready) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: CreateSession on an unloaded model";
    }
    return nullptr;
  }
  if (max_context == 0) {
    max_context = max_context_;
  }
  auto session =
      std::shared_ptr<Session>(new Session(shared_from_this(), max_context));
  session->state_ = NewState(max_context, error_msg);
  if (session->state_ == nullptr) {
    return nullptr;
  }
  return session;
}

bool Session::StepToken(std::int32_t token, std::string* error_msg) {
  if (!model_) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: session without a model";
    }
    return false;
  }
  if (!model_->Step(token, state_, logits_, error_msg)) {
    return false;
  }
  tokens_.push_back(token);
  position_ = static_cast<std::uint32_t>(tokens_.size());
  return true;
}

bool Session::Evaluate(std::int32_t token, std::string* error_msg) {
  return StepToken(token, error_msg);
}

bool Session::RunBatch(std::span<const std::int32_t> tokens,
                       std::span<float> all_logits, std::string* error_msg) {
  if (!model_) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: session without a model";
    }
    return false;
  }
  if (tokens.size() > 1 && BatchedPrefillEnabled()) {
    const bool was = in_prefill_;
    in_prefill_ = true;
    const bool ok =
        model_->Prefill(tokens, state_, logits_, all_logits, error_msg, true);
    in_prefill_ = was;
    if (!ok) {
      return false;
    }
    tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    position_ = static_cast<std::uint32_t>(tokens_.size());
    return true;
  }
  if (!all_logits.empty()) {
    const std::size_t V = logits_.size();
    if (all_logits.size() != tokens.size() * V) {
      if (error_msg != nullptr) {
        *error_msg =
            "raon1: the all-position logits span is not tokens x vocabulary";
      }
      return false;
    }
  }
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    if (!StepToken(tokens[i], error_msg)) {
      return false;
    }
    if (!all_logits.empty()) {
      std::copy(
          logits_.begin(), logits_.end(),
          all_logits.begin() + static_cast<std::ptrdiff_t>(i * logits_.size()));
    }
  }
  return true;
}

bool Session::EvaluateBatch(std::span<const std::int32_t> tokens,
                            std::string* error_msg) {
  return RunBatch(tokens, {}, error_msg);
}

bool Session::EvaluateBatchAll(std::span<const std::int32_t> tokens,
                               std::span<float> all_logits,
                               std::string* error_msg) {
  return RunBatch(tokens, all_logits, error_msg);
}

bool Session::Sync(std::span<const std::int32_t> prompt,
                   std::string* error_msg) {
  // The recurrent state cannot be rewound: a prompt that extends the tokens
  // held continues from the state; anything else replays from the start.
  std::size_t keep = 0;
  const std::size_t n = std::min(prompt.size(), tokens_.size());
  while (keep < n && prompt[keep] == tokens_[keep]) {
    ++keep;
  }
  if (keep < tokens_.size()) {
    Reset();
    keep = 0;
  }
  const bool was = in_prefill_;
  in_prefill_ = true;
  const bool ok = RunBatch(prompt.subspan(keep), {}, error_msg);
  in_prefill_ = was;
  return ok;
}

std::int32_t Session::Argmax() const noexcept {
  if (logits_.empty()) {
    return 0;
  }
  std::int32_t best = 0;
  for (std::size_t i = 1; i < logits_.size(); ++i) {
    if (logits_[i] > logits_[static_cast<std::size_t>(best)]) {
      best = static_cast<std::int32_t>(i);
    }
  }
  return best;
}

void Session::Reset() {
  if (model_ && state_ != nullptr) {
    model_->ResetState(state_);
  }
  position_ = 0;
  tokens_.clear();
  std::fill(logits_.begin(), logits_.end(), 0.0F);
}

std::size_t Session::AllocatedBytes() const noexcept {
  if (state_ == nullptr) {
    return 0;
  }
  const DevState* st = static_cast<const DevState*>(state_);
  return st->bytes + (st->batch != nullptr ? st->batch->bytes : 0);
}

std::size_t Session::SnapshotBytes() const noexcept {
  if (!model_) {
    return 0;
  }
  return model_->SnapshotBytesAt(position_);
}

bool Session::SaveSnapshot(std::vector<std::uint8_t>& out,
                           std::string* error_msg) const {
  if (!model_ || state_ == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: SaveSnapshot on a session without a state";
    }
    return false;
  }
  return model_->SaveSnapshot(state_, tokens_, logits_, out, error_msg);
}

bool Session::RestoreSnapshot(std::span<const std::uint8_t> bytes,
                              std::string* error_msg) {
  if (!model_ || state_ == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "raon1: RestoreSnapshot on a session without a state";
    }
    return false;
  }
  if (!model_->RestoreSnapshot(state_, bytes, tokens_, logits_, error_msg)) {
    return false;
  }
  position_ = static_cast<std::uint32_t>(tokens_.size());
  return true;
}

}  // namespace superroc::models::raon1

#else  // !ENGINE_ENABLE_HIP

#include <memory>
#include <string>
#include <utility>

namespace superroc::models::raon1 {

bool BatchedPrefillEnabled() {
  return false;
}

struct Model::Impl {};

Model::~Model() = default;
const Config& Model::config() const noexcept {
  static const Config kEmpty{};
  return kEmpty;
}
std::string Model::ModelName() const {
  return "raon1";
}
std::size_t Model::ResidentBytes() const noexcept {
  return 0;
}
void Model::SetTrace(Trace /*trace*/) {}
bool Model::Init(const std::string&, const ModelOptions&,
                 std::string* error_msg) {
  if (error_msg != nullptr) {
    *error_msg = "raon1: the ROCm backend is not compiled in";
  }
  return false;
}
std::shared_ptr<Model> Model::Load(const std::string&, const ModelOptions&,
                                   std::string* error_msg) {
  if (error_msg != nullptr) {
    *error_msg = "raon1: the ROCm backend is not compiled in";
  }
  return nullptr;
}
void* Model::NewState(std::uint32_t, std::string*) const {
  return nullptr;
}
void Model::DestroyState(void*) const noexcept {}
void Model::ResetState(void*) const {}
void Model::SetHiddenCapture(void*, std::span<const std::uint32_t>,
                             bool) const {}
std::span<const float> Model::GetHiddenCapture(void*,
                                               std::uint32_t*) const noexcept {
  return {};
}
bool Model::SaveState(void*, std::string* error_msg) const {
  if (error_msg != nullptr) {
    *error_msg = "raon1: the ROCm backend is not compiled in";
  }
  return false;
}
bool Model::RestoreState(void*, std::string* error_msg) const {
  if (error_msg != nullptr) {
    *error_msg = "raon1: the ROCm backend is not compiled in";
  }
  return false;
}
bool Model::Step(std::int32_t, void*, std::span<float>,
                 std::string* error_msg) {
  if (error_msg != nullptr) {
    *error_msg = "raon1: the ROCm backend is not compiled in";
  }
  return false;
}
bool Model::Prefill(std::span<const std::int32_t>, void*, std::span<float>,
                    std::span<float>, std::string* error_msg) {
  if (error_msg != nullptr) {
    *error_msg = "raon1: the ROCm backend is not compiled in";
  }
  return false;
}
std::shared_ptr<Session> Model::CreateSession(core::SessionMode, std::uint32_t,
                                              std::string*) {
  return nullptr;
}
Session::Session(std::shared_ptr<Model> model, std::uint32_t max_context)
    : model_(std::move(model)), max_context_(max_context) {}
Session::~Session() = default;
bool Session::StepToken(std::int32_t, std::string*) {
  return false;
}
bool Session::RunBatch(std::span<const std::int32_t>, std::span<float>,
                       std::string*) {
  return false;
}
bool Session::Evaluate(std::int32_t, std::string*) {
  return false;
}
bool Session::EvaluateBatch(std::span<const std::int32_t>, std::string*) {
  return false;
}
bool Session::EvaluateBatchAll(std::span<const std::int32_t>, std::span<float>,
                               std::string*) {
  return false;
}
bool Session::Sync(std::span<const std::int32_t>, std::string*) {
  return false;
}
std::int32_t Session::Argmax() const noexcept {
  return 0;
}
void Session::Reset() {}
std::size_t Session::AllocatedBytes() const noexcept {
  return 0;
}

}  // namespace superroc::models::raon1

#endif  // ENGINE_ENABLE_HIP
