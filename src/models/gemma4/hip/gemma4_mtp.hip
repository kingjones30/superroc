// gemma4_mtp.hip — implementation of gemma4_mtp.hpp.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

#include "src/core/env.hpp"
#include "src/models/gemma4/draft_words.hpp"
#include "src/models/gemma4/hip/gemma4_attention.hpp"
#include "src/models/gemma4/hip/gemma4_moe.hpp"
#include "src/models/gemma4/hip/gemma4_mtp.hpp"
#include "src/models/gemma4/hip/gemma4_ops.hpp"
#include "src/models/qwen/hip/kernels/dflash_kernels.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/hip/ops/token.hpp"

namespace superroc::hip {
/// Defined in src/models/qwen/hip/kernels/mtp_batch.hip.
void LaunchMtpTop1Probability(const float* logits, std::size_t rows,
                              const std::uint32_t* token, float* probability,
                              hipStream_t stream);
}  // namespace superroc::hip

namespace superroc::models::gemma4::gpu {
namespace {

using core::GgmlType;

constexpr int kWave = 32;
/// A RoPE factor above this marks an identity pair (CONTRACT 1: 1e30).
constexpr float kIdentityFactor = 1e20F;

__device__ __forceinline__ float WaveSum(float x) {
#pragma unroll
  for (int bit = 16; bit >= 1; bit >>= 1) {
    x += __shfl_xor(x, bit, kWave);
  }
  return x;
}

/// One wave per head; lane l owns pairs [kPairs l, kPairs l + kPairs) of
/// both halves. The norm and RoPE arithmetic of the target's q kernel:
/// square sum in lane order then the wave tree, every product rounded, the
/// angle by the running product theta_{i+1} = theta_i * theta_scale.
template<int kPairs>
__global__ void __launch_bounds__(128)
    MtpQNormRopeKernel(float* q, const float* q_norm, const float* factors,
                       float eps, float theta_scale, std::uint32_t heads,
                       std::uint32_t pos) {
#pragma clang fp contract(off)
  constexpr std::uint32_t kDim = 64 * kPairs;
  constexpr std::uint32_t kHalf = kDim / 2;
  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const std::uint32_t head =
      blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave;
  if (head >= heads) {
    return;
  }
  float* src = q + static_cast<std::size_t>(head) * kDim;
  const std::uint32_t d0 = static_cast<std::uint32_t>(lane) * kPairs;
  float lo[kPairs];
  float hi[kPairs];
#pragma unroll
  for (int i = 0; i < kPairs; ++i) {
    lo[i] = src[d0 + i];
    hi[i] = src[kHalf + d0 + i];
  }
  float ss = 0.0F;
#pragma unroll
  for (int i = 0; i < kPairs; ++i) {
    ss = __fadd_rn(ss, __fmul_rn(lo[i], lo[i]));
  }
#pragma unroll
  for (int i = 0; i < kPairs; ++i) {
    ss = __fadd_rn(ss, __fmul_rn(hi[i], hi[i]));
  }
  ss = WaveSum(ss);
  const float mean = ss / static_cast<float>(kDim);
  const float scale = 1.0F / sqrtf(mean + eps);
  float theta = static_cast<float>(pos);
  for (std::uint32_t i = 0; i < d0; ++i) {
    theta = __fmul_rn(theta, theta_scale);
  }
#pragma unroll
  for (int i = 0; i < kPairs; ++i) {
    float a = __fmul_rn(__fmul_rn(lo[i], scale), q_norm[d0 + i]);
    float b = __fmul_rn(__fmul_rn(hi[i], scale), q_norm[kHalf + d0 + i]);
    const float factor = factors != nullptr ? factors[d0 + i] : 1.0F;
    if (factor <= kIdentityFactor) {
      float sn = 0.0F;
      float cs = 1.0F;
      sincosf(theta / factor, &sn, &cs);
      const float ra = a * cs - b * sn;
      const float rb = a * sn + b * cs;
      a = ra;
      b = rb;
    }
    lo[i] = a;
    hi[i] = b;
    theta = __fmul_rn(theta, theta_scale);
  }
#pragma unroll
  for (int i = 0; i < kPairs; ++i) {
    src[d0 + i] = lo[i];
    src[kHalf + d0 + i] = hi[i];
  }
}

__global__ void MtpMapIdsKernel(const std::uint32_t* __restrict__ index,
                                const std::int32_t* __restrict__ map,
                                std::uint32_t n, std::uint32_t map_size,
                                std::uint32_t* __restrict__ out) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const std::uint32_t k = index[i];
    out[i] = k < map_size ? static_cast<std::uint32_t>(map[k]) : 0U;
  }
}

/// x[i] = src[i] (device copy of the fed hidden row into the concat input).
bool DevCopyAsync(void* d, const void* s, std::size_t n, hipStream_t st) {
  return hipMemcpyAsync(d, s, n, hipMemcpyDeviceToDevice, st) == hipSuccess;
}

/// SUPERROC_G4_MTP_BLOCK4 (read once): which Q8_0 matrices of the drafter are
/// replaced at load by 4-bit copies. 1 is the feed-forward of every block, 2
/// (the default) adds Q, the attention output and both projections, 0 keeps
/// the file's own. The copies only steer what is drafted: the target checks
/// every drafted token.
int MtpBlock4Level() {
  static const int level = [] {
    const char* value = core::GetEnv("SUPERROC_G4_MTP_BLOCK4");
    if (value == nullptr || value[0] == '\0') {
      return 2;
    }
    return value[0] == '0' ? 0 : (value[0] == '1' ? 1 : 2);
  }();
  return level;
}

struct DevMat {
  void* p{nullptr};
  GgmlType type{GgmlType::kQ8_0};
  std::size_t rows{0};
  std::size_t cols{0};
};

struct DevBlock {
  bool sliding{true};
  std::uint32_t head_dim{0};
  DevMat q, o, gate, up, down;
  float* attn_norm{nullptr};
  float* q_norm{nullptr};
  float* post_attention_norm{nullptr};
  float* ffn_norm{nullptr};
  float* post_ffw_norm{nullptr};
  float* out_scale{nullptr};
};

}  // namespace

Gemma4Status Gemma4MtpQNormRope(float* q, const float* q_norm,
                                const float* factors, float eps, float base,
                                std::uint32_t head_dim, std::uint32_t heads,
                                std::uint32_t pos, hipStream_t stream) {
  if (q == nullptr || q_norm == nullptr || heads == 0 || heads > 64 ||
      (head_dim != 256 && head_dim != 512) || !(base > 0.0F)) {
    return Gemma4Status::kBadArgument;
  }
  // The reference forward's expression, evaluated on the host.
  const float theta_scale =
      std::pow(base, -2.0F / static_cast<float>(head_dim));
  const std::uint32_t per_block = 4;
  const std::uint32_t blocks = (heads + per_block - 1) / per_block;
  if (head_dim == 256) {
    MtpQNormRopeKernel<4><<<blocks, per_block * kWave, 0, stream>>>(
        q, q_norm, factors, eps, theta_scale, heads, pos);
  } else {
    MtpQNormRopeKernel<8><<<blocks, per_block * kWave, 0, stream>>>(
        q, q_norm, factors, eps, theta_scale, heads, pos);
  }
  return hipGetLastError() == hipSuccess ? Gemma4Status::kOk
                                         : Gemma4Status::kLaunchFailed;
}

namespace {

/// dst row i = src row ids[i], rows of `words` 32-bit words.
__global__ void MtpGatherRowsKernel(const std::uint32_t* __restrict__ src,
                                    const std::int32_t* __restrict__ ids,
                                    std::uint32_t n, std::uint32_t words,
                                    std::uint32_t* __restrict__ dst) {
  const std::size_t at =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t row = at / words;
  if (row < n) {
    dst[at] = src[static_cast<std::size_t>(ids[row]) * words + at % words];
  }
}

}  // namespace

Gemma4Status Gemma4MtpMapIds(const std::uint32_t* index,
                             const std::int32_t* map, std::uint32_t map_size,
                             std::uint32_t n, std::uint32_t* out,
                             hipStream_t stream) {
  if (index == nullptr || map == nullptr || out == nullptr || n == 0 ||
      map_size == 0) {
    return Gemma4Status::kBadArgument;
  }
  MtpMapIdsKernel<<<(n + 255) / 256, 256, 0, stream>>>(index, map, n, map_size,
                                                       out);
  return hipGetLastError() == hipSuccess ? Gemma4Status::kOk
                                         : Gemma4Status::kLaunchFailed;
}

struct MtpGpu::Impl {
  std::unique_ptr<core::GgufReader> reader;
  MtpWeights w;
  std::size_t weight_bytes{0};
  std::vector<void*> allocations;
  DevMat head, pre, post;
  float* output_norm{nullptr};
  float* rope_freqs{nullptr};
  std::uint32_t rot_pairs{0};  // of rope_freqs
  std::vector<DevBlock> blocks;
  // Shortlist (empty: the full head). `words` says which vocabulary rows it
  // holds and is the miss test. draft_mode chooses which head a step scores;
  // the list itself stays put.
  DevMat head_sl;
  std::int32_t* sl_map{nullptr};  // words.Rows() on the device
  DraftWords words;
  std::size_t sl_room{0};     // rows head_sl has room for as set
  float* draw_host{nullptr};  // hipHostMalloc score-row buffer for draws
  std::size_t draw_host_rows{0};
  std::int32_t draw_token{0};  // staging for the drawn token host->device copy
  DraftModeState draft_mode{};
  bool draft_fallback{true};

  [[nodiscard]] bool ScoreList() const noexcept {
    return ListRows() != 0 && draft_mode.mode == kDraftModeList;
  }
  [[nodiscard]] std::uint32_t ListRows() const noexcept {
    return static_cast<std::uint32_t>(words.Rows().size());
  }
  // Scratch.
  float *x0{}, *x{}, *n{}, *q{}, *att{}, *o{}, *attn_out{}, *m{}, *f{},
      *logits{}, *h[2]{};
  std::uint32_t* index{nullptr};
  std::uint32_t* toks{nullptr};  ///< [kMaxDepth + 1]
  float* probs{nullptr};         ///< [kMaxDepth], right behind toks
  void* attn_scratch{nullptr};
  std::size_t attn_scratch_bytes{0};
  std::uint32_t max_context{0};
  int cur_h{0};
  hipEvent_t ev_begin{nullptr};
  hipEvent_t ev_end{nullptr};
  double step_ms{0};
  std::uint64_t step_n{0};

  // Stage trace (SetTrace): the rows of the last step, copied device to
  // device after each stage so a test reads them back and bisects a
  // difference to one operator.
  bool trace{false};
  MtpStageRows rows;
  float* tr_embedding{nullptr};
  float* tr_pre{nullptr};
  float* tr_block_x_in{nullptr};
  float* tr_block_n{nullptr};
  float* tr_block_q{nullptr};
  float* tr_block_att{nullptr};
  float* tr_block_o{nullptr};
  float* tr_block_o_norm{nullptr};
  float* tr_block_attn_out{nullptr};
  float* tr_block_m{nullptr};
  float* tr_block_ffn{nullptr};
  float* tr_block_x_out{nullptr};
  float* tr_final_n{nullptr};
  float* tr_h_out{nullptr};
  std::size_t tr_q_stride{0};

  static constexpr std::uint32_t kMaxDepth = 16;

  ~Impl() {
    if (ev_begin != nullptr) {
      (void)hipEventDestroy(ev_begin);
    }
    if (ev_end != nullptr) {
      (void)hipEventDestroy(ev_end);
    }
    if (draw_host != nullptr) {
      (void)hipHostFree(draw_host);
    }
    for (void* p : allocations) {
      (void)hipFree(p);
    }
  }

  void* Alloc(std::size_t bytes) {
    void* p = nullptr;
    if (hipMalloc(&p, std::max<std::size_t>(bytes, 1)) != hipSuccess) {
      return nullptr;
    }
    allocations.push_back(p);
    return p;
  }
  float* AllocF(std::size_t n) { return static_cast<float*>(Alloc(n * 4)); }

  bool Upload(const TensorRef& t, DevMat* d) {
    const std::size_t bytes = t.SizeBytes();
    d->p = Alloc(bytes);
    d->type = t.type;
    d->rows = static_cast<std::size_t>(t.rows);
    d->cols = static_cast<std::size_t>(t.cols);
    weight_bytes += bytes;
    return d->p != nullptr &&
           hipMemcpy(d->p, t.data, bytes, hipMemcpyHostToDevice) == hipSuccess;
  }
  /// Upload(), then the 4-bit copy (17 bytes for 32 weights) in place of the
  /// Q8_0 matrix when `shrink` is set. A matrix the copy does not cover, or
  /// one without room for it, stays as it is.
  bool UploadDraft(const TensorRef& t, bool shrink, DevMat* d) {
    if (!shrink || t.type != GgmlType::kQ8_0 || t.rows == 0 || t.cols == 0 ||
        t.cols % 32 != 0) {
      return Upload(t, d);
    }
    const std::size_t count =
        static_cast<std::size_t>(t.rows) * static_cast<std::size_t>(t.cols);
    const std::size_t bytes = t.SizeBytes();
    void* staged = nullptr;
    if (hipMalloc(&staged, bytes) != hipSuccess) {
      return Upload(t, d);
    }
    void* copy = Alloc(count / 32 * 17);
    const bool ok = copy != nullptr &&
                    hipMemcpy(staged, t.data, bytes,
                              hipMemcpyHostToDevice) == hipSuccess;
    if (ok) {
      superroc::hip::kernels::LaunchDFlashQuantizeQ8_0ToRocmFp4Fast(
          staged, copy, count, nullptr);
    }
    const bool done = ok && hipDeviceSynchronize() == hipSuccess;
    (void)hipFree(staged);
    if (!done) {
      return Upload(t, d);
    }
    d->p = copy;
    d->type = GgmlType::kQ4_0_ROCMFP4_FAST;
    d->rows = static_cast<std::size_t>(t.rows);
    d->cols = static_cast<std::size_t>(t.cols);
    weight_bytes += count / 32 * 17;
    return true;
  }
  float* UploadVec(const VectorRef& v) {
    const std::size_t n = static_cast<std::size_t>(v.tensor.cols);
    float* p = AllocF(n);
    weight_bytes += n * 4;
    if (p == nullptr || hipMemcpy(p, v.tensor.data, n * 4,
                                  hipMemcpyHostToDevice) != hipSuccess) {
      return nullptr;
    }
    return p;
  }

  /// The feed-forward of one block: all three as 4-bit copies or none.
  bool UploadFfn(const MtpLayerWeights& s, bool shrink, DevBlock* l) {
    if (shrink && UploadDraft(s.ffn_gate, true, &l->gate) &&
        UploadDraft(s.ffn_up, true, &l->up) &&
        UploadDraft(s.ffn_down, true, &l->down) &&
        l->gate.type == l->up.type && l->up.type == l->down.type) {
      return true;
    }
    return Upload(s.ffn_gate, &l->gate) && Upload(s.ffn_up, &l->up) &&
           Upload(s.ffn_down, &l->down);
  }

  void Gemv(const DevMat& m, const float* in, float* out, hipStream_t st) {
    superroc::hip::LaunchGEMV(m.p, m.type, in, out, m.rows, m.cols, st);
  }

  bool Fail(std::string* e, const std::string& what) {
    if (e != nullptr) {
      *e = what;
    }
    return false;
  }

  /// The waiting tokens' rows join the list. No step is running here: Draft()
  /// ends with its stream idle.
  bool AddWaitingRows(hipStream_t st, std::string* e) {
    const auto waiting = words.Waiting(kDraftContextRows);
    const std::uint32_t first = ListRows();
    head_sl.rows = first;
    if (waiting.empty()) {
      return true;
    }
    const auto count = static_cast<std::uint32_t>(waiting.size());
    const auto row_words =
        static_cast<std::uint32_t>(w.token_embd.RowBytes() / sizeof(float));
    std::int32_t* ids = sl_map + first;
    if (hipMemcpyWithStream(ids, waiting.data(), count * sizeof(std::int32_t),
                            hipMemcpyHostToDevice, st) != hipSuccess) {
      return Fail(e, "shortlist rows");
    }
    const std::uint64_t items = static_cast<std::uint64_t>(count) * row_words;
    hipLaunchKernelGGL(
        MtpGatherRowsKernel, dim3(static_cast<unsigned>((items + 255) / 256)),
        dim3(256), 0, st, static_cast<const std::uint32_t*>(head.p), ids, count,
        row_words,
        reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(head_sl.p) +
                                         static_cast<std::size_t>(first) *
                                             w.token_embd.RowBytes()));
    if (hipGetLastError() != hipSuccess) {
      return Fail(e, "shortlist rows");
    }
    words.WaitingCopied();
    head_sl.rows = ListRows();
    return true;
  }

  /// Keeps `n` floats of a stage row when the trace is on.
  void Trace(const float* src, float* dst, std::size_t n, hipStream_t st) {
    if (trace && src != nullptr && dst != nullptr) {
      (void)DevCopyAsync(dst, src, n * sizeof(float), st);
    }
  }

  bool StepImpl(const MtpTargetView& t, const std::uint32_t* d_token,
                const float* h_in, std::uint32_t pos, std::uint32_t* d_next,
                hipStream_t st, std::string* e) {
    const MtpConfig& c = w.config;
    const std::size_t H = c.hidden_size;
    const std::size_t TH = c.target_hidden_size;
    // Every step of a chain reads the same target keys: the drafter writes no
    // state, so only q changes. The sliding mask of the reference is
    // pos - 1023 .. pos - 1, so the target's ring must cover the drafter's
    // window; a narrower ring is refused rather than read short.
    if (pos == 0 || pos > max_context || t.embd == nullptr ||
        t.target_hidden != TH || t.swa.k == nullptr || t.swa.v == nullptr ||
        t.full.vhat == nullptr || t.full_k_norm == nullptr ||
        c.sliding_window < 2 || t.swa.window < c.sliding_window ||
        t.swa.head_dim != c.key_length_swa ||
        // The sliding decode kernel pairs two query heads with one KV head.
        t.swa.kv_heads * 2 != c.num_heads || t.full.head_dim != c.key_length ||
        t.full.kv_heads == 0 || c.num_heads % t.full.kv_heads != 0 ||
        pos > t.full.capacity) {
      return Fail(e, "draft step: bad position or target view");
    }
    superroc::hip::LaunchEmbeddingLookup(t.embd, t.embd_type, d_token, x0, TH,
                                         st);
    if (Gemma4Scale(x0, TH, EmbeddingScale(static_cast<std::uint32_t>(TH)),
                    st) != Gemma4Status::kOk ||
        !DevCopyAsync(x0 + TH, h_in, TH * sizeof(float), st)) {
      return Fail(e, "draft input");
    }
    Trace(x0, tr_embedding, 2 * TH, st);
    Gemv(pre, x0, x, st);
    Trace(x, tr_pre, H, st);
    for (std::uint32_t b = 0; b < c.block_count; ++b) {
      const DevBlock& l = blocks[b];
      const std::uint32_t d = l.head_dim;
      const std::size_t at = static_cast<std::size_t>(b);
      Trace(x, tr_block_x_in + at * H, H, st);
      superroc::hip::LaunchRMSNorm(x, l.attn_norm, n, H, c.rms_eps, st);
      Trace(n, tr_block_n + at * H, H, st);
      Gemv(l.q, n, q, st);
      if (Gemma4MtpQNormRope(
              q, l.q_norm, l.sliding ? nullptr : rope_freqs, c.rms_eps,
              l.sliding ? c.rope_freq_base_swa : c.rope_freq_base, d,
              c.num_heads, pos, st) != Gemma4Status::kOk) {
        return Fail(e, "q norm rope");
      }
      const std::size_t qw = static_cast<std::size_t>(c.num_heads) * d;
      Trace(q, tr_block_q + at * tr_q_stride, qw, st);
      Gemma4Status s = Gemma4Status::kOk;
      if (l.sliding) {
        // Keys pos - 1023 .. pos - 1: the target kernel at pos - 1 with a
        // window one shorter than the drafter's.
        Gemma4RingView ring = t.swa;
        ring.window = c.sliding_window - 1;
        s = Gemma4AttnSlidingDecode(q, ring, pos - 1, c.num_heads, att,
                                    attn_scratch, attn_scratch_bytes, st);
      } else {
        Gemma4RopeParams rope;
        rope.base = c.rope_freq_base;
        rope.factors = rope_freqs;
        rope.head_dim = d;
        rope.rot_pairs = rot_pairs;
        s = Gemma4AttnFullDecode(q, t.full, t.full_k_norm, rope, pos - 1,
                                 c.num_heads, att, attn_scratch,
                                 attn_scratch_bytes, st);
      }
      if (s != Gemma4Status::kOk) {
        return Fail(e, "draft attention");
      }
      Trace(att, tr_block_att + at * tr_q_stride, qw, st);
      Gemv(l.o, att, o, st);
      Trace(o, tr_block_o + at * H, H, st);
      superroc::hip::LaunchRMSNorm(o, l.post_attention_norm, o, H, c.rms_eps,
                                   st);
      Trace(o, tr_block_o_norm + at * H, H, st);
      superroc::hip::LaunchResidualAdd(o, x, attn_out, H, st);
      Trace(attn_out, tr_block_attn_out + at * H, H, st);
      superroc::hip::LaunchRMSNorm(attn_out, l.ffn_norm, m, H, c.rms_eps, st);
      Trace(m, tr_block_m + at * H, H, st);
      // The three matrices always have one type: UploadFfn() sees to it.
      const Gemma4WeightType ffn_type = l.gate.type == GgmlType::kQ8_0
                                            ? Gemma4WeightType::kQ8_0
                                            : Gemma4WeightType::kQ4_0Rocmfp4Fast;
      if (Gemma4DenseGeluDecode(ffn_type, l.gate.p, l.up.p,
                                l.down.p, m, static_cast<std::uint32_t>(H),
                                c.feed_forward_length, f,
                                st) != Gemma4Status::kOk) {
        return Fail(e, "draft feed-forward");
      }
      Trace(f, tr_block_ffn + at * H, H, st);
      superroc::hip::LaunchRMSNorm(f, l.post_ffw_norm, f, H, c.rms_eps, st);
      if (Gemma4AddScale(f, attn_out, l.out_scale, H, x, st) !=
          Gemma4Status::kOk) {
        return Fail(e, "draft residual");
      }
      Trace(x, tr_block_x_out + at * H, H, st);
    }
    superroc::hip::LaunchRMSNorm(x, output_norm, n, H, c.rms_eps, st);
    Trace(n, tr_final_n, H, st);
    const int next = 1 - cur_h;
    Gemv(post, n, h[next], st);
    Trace(h[next], tr_h_out, TH, st);
    cur_h = next;
    if (!ScoreList()) {
      Gemv(head, n, logits, st);
      superroc::hip::LaunchGPUArgmax(logits, d_next, head.rows, st);
    } else {
      Gemv(head_sl, n, logits, st);
      superroc::hip::LaunchGPUArgmax(logits, index, ListRows(), st);
      if (Gemma4MtpMapIds(index, sl_map, ListRows(), 1, d_next, st) !=
          Gemma4Status::kOk) {
        return Fail(e, "shortlist map");
      }
    }
    return hipGetLastError() == hipSuccess || Fail(e, "draft launch");
  }
};

MtpGpu::MtpGpu(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MtpGpu::~MtpGpu() = default;

std::unique_ptr<MtpGpu> MtpGpu::Load(const std::string& path,
                                     std::uint32_t max_context,
                                     std::string* error_msg) {
  auto impl = std::make_unique<Impl>();
  impl->reader = core::GgufReader::OpenFile(
      path, error_msg, core::GgufReader::FileRole::kMetadata);
  if (!impl->reader) {
    return nullptr;
  }
  auto config = MtpConfig::FromGguf(*impl->reader, error_msg);
  if (!config) {
    return nullptr;
  }
  auto w = MtpWeights::Bind(*impl->reader, *config, error_msg);
  if (!w) {
    return nullptr;
  }
  impl->w = std::move(*w);
  Impl& m = *impl;
  const MtpConfig& c = m.w.config;
  const int block4 = MtpBlock4Level();
  bool ok = m.Upload(m.w.token_embd, &m.head) &&
            m.UploadDraft(m.w.pre_projection, block4 >= 2, &m.pre) &&
            m.UploadDraft(m.w.post_projection, block4 >= 2, &m.post);
  m.output_norm = m.UploadVec(m.w.output_norm);
  m.rope_freqs = m.UploadVec(m.w.rope_freqs);
  m.rot_pairs = Gemma4RotatingPairs(
      {static_cast<const float*>(m.w.rope_freqs.tensor.data),
       static_cast<std::size_t>(m.w.rope_freqs.tensor.cols)});
  ok = ok && m.output_norm != nullptr && m.rope_freqs != nullptr;
  for (std::uint32_t b = 0; ok && b < c.block_count; ++b) {
    const MtpLayerWeights& s = m.w.layers[b];
    DevBlock l;
    l.sliding = s.sliding;
    l.head_dim = c.HeadDim(b);
    ok = m.UploadDraft(s.attn_q, block4 >= 2, &l.q) &&
         m.UploadDraft(s.attn_output, block4 >= 2, &l.o) &&
         m.UploadFfn(s, block4 >= 1, &l);
    l.attn_norm = m.UploadVec(s.attn_norm);
    l.q_norm = m.UploadVec(s.attn_q_norm);
    l.post_attention_norm = m.UploadVec(s.post_attention_norm);
    l.ffn_norm = m.UploadVec(s.ffn_norm);
    l.post_ffw_norm = m.UploadVec(s.post_ffw_norm);
    l.out_scale = m.UploadVec(s.layer_output_scale);
    ok = ok && l.attn_norm && l.q_norm && l.post_attention_norm && l.ffn_norm &&
         l.post_ffw_norm && l.out_scale;
    m.blocks.push_back(l);
  }
  const std::size_t H = c.hidden_size;
  const std::size_t TH = c.target_hidden_size;
  const std::size_t QW = static_cast<std::size_t>(c.num_heads) * c.key_length;
  m.x0 = m.AllocF(2 * TH);
  m.x = m.AllocF(H);
  m.n = m.AllocF(H);
  m.q = m.AllocF(QW);
  m.att = m.AllocF(QW);
  m.o = m.AllocF(H);
  m.attn_out = m.AllocF(H);
  m.m = m.AllocF(H);
  m.f = m.AllocF(H);
  m.logits = m.AllocF(c.vocab_size);
  m.h[0] = m.AllocF(TH);
  m.h[1] = m.AllocF(TH);
  m.index = static_cast<std::uint32_t*>(m.Alloc(sizeof(std::uint32_t)));
  m.toks = static_cast<std::uint32_t*>(
      m.Alloc((2 * Impl::kMaxDepth + 1) * sizeof(std::uint32_t)));
  if (m.toks != nullptr) {
    m.probs = reinterpret_cast<float*>(m.toks + Impl::kMaxDepth + 1);
  }
  m.max_context = max_context;
  m.attn_scratch_bytes = Gemma4AttnDecodeScratchBytes(max_context, c.num_heads);
  m.attn_scratch = m.Alloc(m.attn_scratch_bytes);
  // Stage trace buffers (SetTrace enables the per-stage copies).
  const std::size_t B = c.block_count;
  m.tr_q_stride = QW;
  m.tr_embedding = m.AllocF(2 * TH);
  m.tr_pre = m.AllocF(H);
  m.tr_block_x_in = m.AllocF(B * H);
  m.tr_block_n = m.AllocF(B * H);
  m.tr_block_q = m.AllocF(B * QW);
  m.tr_block_att = m.AllocF(B * QW);
  m.tr_block_o = m.AllocF(B * H);
  m.tr_block_o_norm = m.AllocF(B * H);
  m.tr_block_attn_out = m.AllocF(B * H);
  m.tr_block_m = m.AllocF(B * H);
  m.tr_block_ffn = m.AllocF(B * H);
  m.tr_block_x_out = m.AllocF(B * H);
  m.tr_final_n = m.AllocF(H);
  m.tr_h_out = m.AllocF(TH);
  m.rows.embedding = m.tr_embedding;
  m.rows.pre = m.tr_pre;
  m.rows.block_x_in = m.tr_block_x_in;
  m.rows.block_n = m.tr_block_n;
  m.rows.block_q = m.tr_block_q;
  m.rows.block_att = m.tr_block_att;
  m.rows.block_o = m.tr_block_o;
  m.rows.block_o_norm = m.tr_block_o_norm;
  m.rows.block_attn_out = m.tr_block_attn_out;
  m.rows.block_m = m.tr_block_m;
  m.rows.block_ffn = m.tr_block_ffn;
  m.rows.block_x_out = m.tr_block_x_out;
  m.rows.final_n = m.tr_final_n;
  m.rows.logits = m.logits;
  m.rows.h_out = m.tr_h_out;
  m.rows.blocks = c.block_count;
  m.rows.hidden = c.hidden_size;
  m.rows.q_stride = static_cast<std::uint32_t>(QW);
  if (hipEventCreate(&m.ev_begin) != hipSuccess) {
    m.ev_begin = nullptr;
  }
  if (hipEventCreate(&m.ev_end) != hipSuccess) {
    m.ev_end = nullptr;
  }
  ok = ok && m.x0 && m.x && m.n && m.q && m.att && m.o && m.attn_out && m.m &&
       m.f && m.logits && m.h[0] && m.h[1] && m.index && m.toks &&
       m.attn_scratch && m.tr_embedding && m.tr_pre && m.tr_block_x_in &&
       m.tr_block_n && m.tr_block_q && m.tr_block_att && m.tr_block_o &&
       m.tr_block_o_norm && m.tr_block_attn_out && m.tr_block_m &&
       m.tr_block_ffn && m.tr_block_x_out && m.tr_final_n && m.tr_h_out;
  if (!ok) {
    if (error_msg != nullptr) {
      *error_msg = "drafter upload or scratch allocation failed";
    }
    return nullptr;
  }
  // The scores of a drawn draft, taken now so that no request has to ask for
  // them when the memory is full; else the first drawn draft asks.
  const auto vocab = static_cast<std::size_t>(m.w.config.vocab_size);
  if (hipHostMalloc(&m.draw_host, vocab * sizeof(float)) == hipSuccess) {
    m.draw_host_rows = vocab;
  } else {
    m.draw_host = nullptr;
    (void)hipGetLastError();  // answered here, not an error of a launch
  }
  return std::unique_ptr<MtpGpu>(new MtpGpu(std::move(impl)));
}

const MtpConfig& MtpGpu::config() const noexcept {
  return impl_->w.config;
}
std::size_t MtpGpu::WeightBytes() const noexcept {
  return impl_->weight_bytes;
}
const float* MtpGpu::Logits() const noexcept {
  return impl_->logits;
}
std::size_t MtpGpu::LogitCount() const noexcept {
  return impl_->ScoreList() ? impl_->ListRows() : impl_->head.rows;
}
const float* MtpGpu::HiddenOut() const noexcept {
  return impl_->h[impl_->cur_h];
}

void MtpGpu::SetTrace(bool enabled) noexcept {
  impl_->trace = enabled;
}

const MtpStageRows& MtpGpu::TraceRows() const noexcept {
  return impl_->rows;
}

void MtpGpu::ResetStepTime() noexcept {
  impl_->step_ms = 0;
  impl_->step_n = 0;
}

double MtpGpu::StepTimeMs() const noexcept {
  return impl_->step_ms;
}

std::uint64_t MtpGpu::StepTimeCount() const noexcept {
  return impl_->step_n;
}

bool MtpGpu::SetShortlist(const std::vector<std::int32_t>& ids,
                          std::string* error_msg) {
  Impl& m = *impl_;
  // The rows are copied over the buffer a pending step may still read.
  if (hipDeviceSynchronize() != hipSuccess) {
    return m.Fail(error_msg, "shortlist: device synchronisation failed");
  }
  m.words = {};
  if (ids.empty()) {
    return true;
  }
  const TensorRef& t = m.w.token_embd;
  if (ids.size() > t.rows) {
    return m.Fail(error_msg, "shortlist larger than the vocabulary");
  }
  std::vector<std::uint8_t> seen(static_cast<std::size_t>(t.rows), 0);
  for (const std::int32_t id : ids) {
    if (id < 0 || static_cast<std::uint64_t>(id) >= t.rows ||
        seen[static_cast<std::size_t>(id)] != 0) {
      return m.Fail(error_msg, "shortlist id out of range or repeated");
    }
    seen[static_cast<std::size_t>(id)] = 1;
  }
  const std::size_t rb = t.RowBytes();
  std::vector<std::uint8_t> rows(ids.size() * rb);
  for (std::size_t i = 0; i < ids.size(); ++i) {
    std::memcpy(rows.data() + i * rb,
                static_cast<const std::uint8_t*>(t.data) +
                    static_cast<std::size_t>(ids[i]) * rb,
                rb);
  }
  if (rb % sizeof(std::uint32_t) != 0) {
    return m.Fail(error_msg, "shortlist row size");
  }
  if (m.head_sl.p == nullptr || m.sl_room < ids.size()) {
    m.sl_room = ids.size();
    m.head_sl.p = m.Alloc(rows.size() + kDraftContextRows * rb);
    m.sl_map = static_cast<std::int32_t*>(
        m.Alloc((ids.size() + kDraftContextRows) * sizeof(std::int32_t)));
    if (m.head_sl.p == nullptr || m.sl_map == nullptr) {
      return m.Fail(error_msg, "shortlist allocation");
    }
  }
  m.head_sl.type = t.type;
  m.head_sl.rows = ids.size();
  m.head_sl.cols = static_cast<std::size_t>(t.cols);
  if (hipMemcpy(m.head_sl.p, rows.data(), rows.size(), hipMemcpyHostToDevice) !=
          hipSuccess ||
      hipMemcpy(m.sl_map, ids.data(), ids.size() * sizeof(std::int32_t),
                hipMemcpyHostToDevice) != hipSuccess) {
    return m.Fail(error_msg, "shortlist upload");
  }
  m.words.Set(ids, static_cast<std::size_t>(t.rows));
  return true;
}

void MtpGpu::ObserveEmitted(const std::int32_t* tokens, std::uint32_t n) {
  Impl& m = *impl_;
  if (!m.draft_fallback || m.ListRows() == 0 || tokens == nullptr || n == 0) {
    return;
  }
  for (std::uint32_t i = 0; i < n; ++i) {
    DraftModePush(&m.draft_mode, !m.words.OnList(tokens[i]));
  }
  NoteContext({tokens, n});
}

void MtpGpu::NoteContext(std::span<const std::int32_t> tokens) {
  impl_->words.Note(tokens);
}

void MtpGpu::BeginContext() noexcept {
  impl_->words.BeginText();
}

void MtpGpu::KeepThisContext() {
  impl_->words.KeepThisText();
  ResetDraftMode();
}

void MtpGpu::ResetDraftMode() noexcept {
  DraftModeReset(&impl_->draft_mode);
}

DraftModeState MtpGpu::SaveDraftMode() const {
  return impl_->draft_mode;
}

void MtpGpu::RestoreDraftMode(const DraftModeState& state) noexcept {
  impl_->draft_mode = state;
  if (impl_->draft_mode.mode != kDraftModeFull) {
    impl_->draft_mode.mode = kDraftModeList;
  }
}

void MtpGpu::SetDraftFallback(bool enabled) noexcept {
  impl_->draft_fallback = enabled;
}

bool MtpGpu::DraftFallbackEnabled() const noexcept {
  return impl_->draft_fallback;
}

bool MtpGpu::ShortlistActive() const noexcept {
  return impl_->ListRows() != 0;
}

bool MtpGpu::Step(const MtpTargetView& target, const std::uint32_t* d_token,
                  const float* h_in, std::uint32_t pos, std::uint32_t* d_next,
                  hipStream_t stream, std::string* error_msg) {
  if (d_token == nullptr || h_in == nullptr || d_next == nullptr) {
    return impl_->Fail(error_msg, "draft step: null argument");
  }
  return impl_->StepImpl(target, d_token, h_in, pos, d_next, stream, error_msg);
}

bool MtpGpu::Draft(
    const MtpTargetView& target, std::int32_t token, const float* h_in,
    std::uint32_t pos, std::uint32_t depth, std::int32_t* out,
    hipStream_t stream, std::string* error_msg, float* probability,
    float stop_below, std::uint32_t* drafted, std::uint32_t looks,
    const std::function<std::int32_t(std::span<const float> scores,
                                     std::span<const std::uint32_t> map)>*
        draw) {
  Impl& m = *impl_;
  if (depth == 0 || depth > Impl::kMaxDepth || out == nullptr ||
      h_in == nullptr || token < 0 ||
      static_cast<std::uint32_t>(token) >= m.w.config.vocab_size) {
    return m.Fail(error_msg, "draft: bad depth, token or argument");
  }
  const bool drawing = draw != nullptr;
  if (drawing && probability == nullptr) {
    return m.Fail(error_msg, "draft: draw needs probability");
  }
  if (!drawing && (probability == nullptr || !(stop_below > 0.0F))) {
    looks = 0;
  }
  if (!m.AddWaitingRows(stream, error_msg)) {
    return false;
  }
  if (drawing) {
    const std::size_t need = static_cast<std::size_t>(m.w.config.vocab_size);
    if (m.draw_host == nullptr || m.draw_host_rows < need) {
      if (m.draw_host != nullptr) {
        (void)hipHostFree(m.draw_host);
        m.draw_host = nullptr;
        m.draw_host_rows = 0;
      }
      if (hipHostMalloc(&m.draw_host, need * sizeof(float)) != hipSuccess ||
          m.draw_host == nullptr) {
        m.draw_host = nullptr;
        m.draw_host_rows = 0;
        return m.Fail(error_msg, "draft draw buffer");
      }
      m.draw_host_rows = need;
    }
  }
  const auto t0 = static_cast<std::uint32_t>(token);
  bool timed = m.ev_begin != nullptr && m.ev_end != nullptr &&
               hipEventRecord(m.ev_begin, stream) == hipSuccess;
  if (hipMemcpyAsync(m.toks, &t0, sizeof(t0), hipMemcpyHostToDevice, stream) !=
      hipSuccess) {
    return m.Fail(error_msg, "draft token copy");
  }
  // The tokens, and the probabilities behind them when they were asked for,
  // in one copy.
  std::uint32_t host[2 * Impl::kMaxDepth];
  const std::size_t words =
      probability != nullptr ? Impl::kMaxDepth + depth : depth;
  const float* hin = h_in;
  std::uint32_t steps = 0;
  for (bool more = true; more;) {
    const std::uint32_t i = steps;
    if (!m.StepImpl(target, m.toks + i, hin, pos, m.toks + i + 1, stream,
                    error_msg)) {
      return false;
    }
    if (probability != nullptr) {
      superroc::hip::LaunchMtpTop1Probability(
          m.logits, LogitCount(), m.ScoreList() ? m.index : m.toks + i + 1,
          m.probs + i, stream);
    }
    hin = m.h[m.cur_h];
    more = ++steps < depth;
    if (!drawing && more && i >= looks) {
      continue;
    }
    if (hipMemcpyAsync(host, m.toks + 1, words * sizeof(std::uint32_t),
                       hipMemcpyDeviceToHost, stream) != hipSuccess) {
      return m.Fail(error_msg, "draft result copy");
    }
    std::size_t row_count = 0;
    if (drawing) {
      row_count = LogitCount();
      if (hipMemcpyAsync(m.draw_host, m.logits, row_count * sizeof(float),
                         hipMemcpyDeviceToHost, stream) != hipSuccess) {
        return m.Fail(error_msg, "draft result copy");
      }
    }
    if (timed && hipEventRecord(m.ev_end, stream) != hipSuccess) {
      timed = false;
    }
    if (hipStreamSynchronize(stream) != hipSuccess) {
      return m.Fail(error_msg, "draft result copy");
    }
    if (drawing) {
      float p = 0.0F;
      std::memcpy(&p, host + Impl::kMaxDepth + i, sizeof(p));
      if (p < stop_below) {
        // Ends in front of this token: neither drawn nor reported. The
        // decision uses the row alone, before any draw, so nothing is biased.
        steps = i;
        more = false;
        break;
      }
      std::span<const float> scores(m.draw_host, row_count);
      std::span<const std::uint32_t> map_span;
      if (m.ScoreList()) {
        map_span = m.words.Rows();
      }
      const std::int32_t drawn = (*draw)(scores, map_span);
      host[i] = static_cast<std::uint32_t>(drawn);
      if (more) {
        m.draw_token = drawn;
        if (hipMemcpyAsync(m.toks + i + 1, &m.draw_token, sizeof(m.draw_token),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
          return m.Fail(error_msg, "draft token copy");
        }
      }
      continue;
    }
    if (more) {
      float p = 0.0F;
      std::memcpy(&p, host + Impl::kMaxDepth + i, sizeof(p));
      more = !(p < stop_below);
    }
  }
  if (timed) {
    float ms = 0.0F;
    if (hipEventElapsedTime(&ms, m.ev_begin, m.ev_end) == hipSuccess) {
      m.step_ms += static_cast<double>(ms);
      m.step_n += steps;
    }
  }
  for (std::uint32_t i = 0; i < steps; ++i) {
    out[i] = static_cast<std::int32_t>(host[i]);
  }
  if (probability != nullptr) {
    std::memcpy(probability, host + Impl::kMaxDepth, steps * sizeof(float));
  }
  if (drafted != nullptr) {
    *drafted = steps;
  }
  return true;
}

}  // namespace superroc::models::gemma4::gpu
