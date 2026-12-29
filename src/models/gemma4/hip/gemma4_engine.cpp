// gemma4_engine.cpp — the gemma4 GPU engine (see gemma4_engine.hpp).
//
// Op order per block is reference.cpp's (CPU reference forward): attn_norm,
// q/k/v projections, q/k norm + RoPE + cache write, attention, o projection,
// post_attention_norm, residual; dense GELU branch with post_ffw_norm_1;
// router (weightless norm * 1/sqrt(hidden) * gate_inp.scale, F32 product,
// softmax top-k, per-expert scale once); routed experts on pre_ffw_norm_2
// with post_ffw_norm_2; sum, post_ffw_norm, residual, layer_output_scale.

#include "src/models/gemma4/hip/gemma4_engine.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <optional>
#include <span>
#include <utility>

#include "src/core/cache_timeline.hpp"
#include "src/core/env.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/hip/direct_step.hpp"
#include "src/core/hip/pass_pacer.hpp"
#include "src/core/hip/split_head_host.hpp"
#include "src/core/hip/state_memory.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/core/rocm_fp4/superroc_fp4_wmma.hpp"
#include "src/models/gemma4/hip/gemma4_attention.hpp"
#include "src/models/gemma4/hip/gemma4_kernels.hpp"
#include "src/models/gemma4/hip/gemma4_moe.hpp"
#include "src/models/gemma4/hip/gemma4_mtp.hpp"
#include "src/models/gemma4/hip/gemma4_npu.hpp"
#include "src/models/gemma4/hip/gemma4_ops.hpp"
#include "src/models/gemma4/hip/gemma4_router.hpp"
#include "src/models/gemma4/weights.hpp"
#include "src/models/qwen/hip/dense_fp5.hpp"
#include "src/models/qwen/hip/fp4_launch.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"
#include "src/models/qwen/hip/ops/step_fuse.hpp"
#include "src/models/qwen/hip/ops/token.hpp"
#include "src/models/qwen/moe/qwen_moe_prefill.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/npu/npu_request.hpp"

namespace superroc::models::gemma4::gpu {
namespace {

using core::GgmlType;

/// Ring rows of a sliding block: window + prompt chunk (CONTRACT 2.1).
constexpr std::uint32_t kRingRows = 3072;
/// The largest reduction width of the projections (full-block attn_output).
constexpr std::size_t kMaxReduction = 8192;

std::string HipError(const char* what) {
  return std::string(what) + ": " + hipGetErrorString(hipGetLastError());
}

/// SUPERROC_G4_F16_PROMPT, read once: how much of a prompt pass runs on
/// half-precision activations. 1 = the attention projections, 2 = the dense FFN
/// too, 3 (default) = the routed experts too; 0 = nothing, every product takes
/// the 8-bit activations of the single-row step.
int G4F16PromptMode() {
  static const int mode = [] {
    const char* e = ::getenv("SUPERROC_G4_F16_PROMPT");
    if (e != nullptr && e[0] >= '0' && e[0] <= '2' && e[1] == '\0') {
      return e[0] - '0';
    }
    return 3;
  }();
  return mode;
}

/// SUPERROC_G4_LEAN_ATTENTION, read once: by default the attention of a prompt
/// pass computes with queries, keys and weights of one half each; 0 = a second
/// half carries what the first one rounds away, at twice the products.
bool G4LeanAttention() {
  static const bool on = [] {
    const char* e = ::getenv("SUPERROC_G4_LEAN_ATTENTION");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  return on;
}

/// SUPERROC_G4_F16_KERNEL, read once: split = the F16 route above launches
/// the register-weight tile (Fp4SplitF16GemmKernel<256,128,2,8,1,FAST,true>,
/// via Fp4DenseRegF16Gemm) whenever n_tokens, m and k are whole tile
/// multiples; split2 = the same launcher with the kernel's split-store
/// epilogue (<...,FAST,false>), whose store alternates between the output
/// and a null gate pointer and so is not a dense GEMM (dropped at quality;
/// kept here only as the requested second value); unset, 0 or any other
/// value = Fp4DenseF16Gemm (today's kernel) everywhere.
int G4F16KernelMode() {
  static const int mode = [] {
    const char* e = ::getenv("SUPERROC_G4_F16_KERNEL");
    if (e == nullptr) {
      return 0;
    }
    if (std::strcmp(e, "split") == 0) {
      return 1;
    }
    if (std::strcmp(e, "split2") == 0) {
      return 2;
    }
    return 0;
  }();
  return mode;
}

/// SUPERROC_G4_DOWN_ORDER, read once: the GridTile launch order the F16
/// route passes for its down-type projections (k > m; decimal or 0x hex).
/// Unset, empty or unparsable = kTokGroupDefault = each launcher's own
/// measured order (today's walk); every order returns the same bits.
std::uint32_t G4DownOrder() {
  static const std::uint32_t order = [] {
    const char* e = ::getenv("SUPERROC_G4_DOWN_ORDER");
    if (e == nullptr || e[0] == '\0') {
      return ::superroc::models::qwen38_flash_next::rocm::kTokGroupDefault;
    }
    return static_cast<std::uint32_t>(std::strtoul(e, nullptr, 0));
  }();
  return order;
}

/// SUPERROC_G4_PROMPT_TAILS, read once: 0 = the prompt pass of a routed model
/// runs the steps after the attention and after the experts as nine launches
/// instead of two. The rows are the same bit for bit.
bool G4PromptTails() {
  static const bool on = [] {
    const char* e = ::getenv("SUPERROC_G4_PROMPT_TAILS");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  return on;
}

/// SUPERROC_G4_HALF_ROWS, read once: by default a routed prompt block keeps
/// 16-bit rows between its kernels; 0 = the F32 path.
bool G4HalfRows() {
  static const bool on = [] {
    const char* e = ::getenv("SUPERROC_G4_HALF_ROWS");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  return on;
}

/// SUPERROC_G4_PROMPT_QUEUE, read once: 0 = the prompt pass launches on the
/// engine's stream and waits for it before and after each projection, whose
/// kernels launch on the default stream; Q, K and V each convert the same
/// input, and every token is looked up by a launch of its own. The rows are
/// the same bit for bit.
bool G4PromptQueue() {
  static const bool on = [] {
    const char* e = ::getenv("SUPERROC_G4_PROMPT_QUEUE");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  return on;
}

void* DevAlloc(std::size_t bytes) {
  void* p = nullptr;
  if (hipMalloc(&p, std::max<std::size_t>(bytes, 1)) != hipSuccess) {
    return nullptr;
  }
  return p;
}

/// Copies through one pinned 64 MiB bounce buffer: a plain copy out of the
/// GGUF mapping would pin the whole file-backed range on this unified-memory
/// machine.
bool DevCopy(void* d, const void* s, std::size_t n) {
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
    const std::size_t c = std::min(kChunk, n - off);
    std::memcpy(bounce, src + off, c);
    if (hipMemcpy(dst + off, bounce, c, hipMemcpyHostToDevice) != hipSuccess) {
      return false;
    }
  }
  return true;
}

struct DevTensor {
  void* p{nullptr};
  GgmlType type{GgmlType::kF32};
  std::uint64_t cols{0};
  std::uint64_t rows{0};
  std::uint64_t experts{1};
  std::uint64_t bytes{0};  ///< device bytes as stored (after any repack)
};

struct DevLayer {
  bool full{false};
  std::uint32_t head_dim{0};
  std::uint32_t kv_heads{0};
  DevTensor q, k, v, o, gate, up, down, gate_inp, gate_up_exps, down_exps;
  float* attn_norm{nullptr};
  float* q_norm{nullptr};
  float* k_norm{nullptr};
  float* post_attention_norm{nullptr};
  float* ffn_norm{nullptr};
  float* post_ffw_norm{nullptr};
  float* pre_ffw_norm_2{nullptr};
  float* post_ffw_norm_1{nullptr};
  float* post_ffw_norm_2{nullptr};
  float* gate_inp_scale{nullptr};
  float* down_exps_scale{nullptr};
  float* layer_output_scale{nullptr};
};

/// Rows the attention of a prompt pass takes at once (a sliding block's ring
/// holds the window and this many rows).
constexpr std::uint32_t kAttentionRows = 2048;

/// Rows of one prompt pass. A routed model takes 8,192: every expert then gets
/// more rows, so fewer of its kernels' row blocks run partly filled.
/// Dense models gain little from it and hold large buffers per row.
/// SUPERROC_G4_PASS_ROWS=2048, 4096, 8192 or 16384 sets it for both kinds.
std::uint32_t PromptPassRows(const Config& config) {
  static const int asked = [] {
    const char* env = ::superroc::core::GetEnv("SUPERROC_G4_PASS_ROWS");
    return env == nullptr ? 0 : std::atoi(env);
  }();
  if (asked == 2048 || asked == 4096 || asked == 8192 || asked == 16384) {
    return static_cast<std::uint32_t>(asked);
  }
  return config.expert_count != 0 ? 8192 : 2048;
}

Gemma4WeightType KernelType(GgmlType t) {
  switch (t) {
    case GgmlType::kQ4_0_ROCMFP4:
      return Gemma4WeightType::kQ4_0Rocmfp4;
    case GgmlType::kQ4_0_ROCMFP4_FAST:
      return Gemma4WeightType::kQ4_0Rocmfp4Fast;
    case GgmlType::kQ5_0_ROCMFP5:
      return Gemma4WeightType::kQ5_0Rocmfp5;
    default:
      return Gemma4WeightType::kQ8_0;
  }
}

/// The K-quant types of other people's files. Their products run one after the
/// other through the general GEMM and GEMV; the fused Gemma kernels take
/// ROCmFP4 and Q8_0 only.
/// ROCmFP5 (5.25 bits) matrices take the same separate products, through their
/// own kernels.
bool PlainQuant(GgmlType t) {
  return superroc::hip::IsDenseFp5(t) ||
         (superroc::hip::detail::IsNativeWmmaQuant(t) &&
          !superroc::hip::IsRocmFp4(t));
}

bool RingCopy(std::uint8_t* ring, std::uint8_t* host, std::uint32_t first,
              std::uint32_t count, std::uint32_t ring_rows,
              std::size_t row_bytes, bool to_host);

}  // namespace

std::string Engine::PromptRouteIdentity() {
  std::string identity = "prompt=" + std::to_string(G4F16PromptMode());
  if (G4LeanAttention()) {
    identity += " attention=lean";
  }
  if (G4HalfRows()) {
    identity += " rows=half";
  }
  switch (G4F16KernelMode()) {
    case 1:
      identity += " kernel=split";
      break;
    case 2:
      identity += " kernel=split2";
      break;
    default:
      identity += " kernel=dense";
      break;
  }
  char order[24];
  std::snprintf(order, sizeof(order), " down_order=%#x", G4DownOrder());
  identity += order;
  return identity;
}

namespace {
// The shared prompt kernels launch on the default stream. A whole prompt pass
// runs there, in order, so no launch waits for another stream; each pass still
// ends with a wait for all of it.
template<class I>
struct OneQueue {
  explicit OneQueue(I& impl) : e(impl), own(impl.stream) {
    if (G4PromptQueue()) {
      ok = hipStreamSynchronize(own) == hipSuccess;
      e.stream = nullptr;
    }
  }
  ~OneQueue() {
    if (e.stream != own) {
      (void)hipStreamSynchronize(nullptr);
      e.stream = own;
    }
  }
  OneQueue(const OneQueue&) = delete;
  OneQueue& operator=(const OneQueue&) = delete;
  I& e;
  hipStream_t own;
  bool ok = true;
};
}  // namespace

// Shared only by snapshots of the same, unmodified leading rows.
// A session holds a weak reference so eviction returns the allocation.
struct StateCopy::Prefix {
  void* data{};
  int device{-1};
  std::uint32_t count{};
  std::size_t stride{};
  std::vector<std::size_t> widths;

  std::size_t Bytes() const { return stride * count; }
  ~Prefix() {
    if (data) {
      (void)hipSetDevice(device);
      (void)superroc::core::hip::StateMemory::Shared().Give(data);
    }
  }
};

struct Engine::Impl {
  mutable std::weak_ptr<const StateCopy::Prefix> live_prefix;
  std::unique_ptr<core::GgufReader> reader;
  Config config;
  EngineOptions options;
  std::vector<void*> allocations;
  std::size_t weight_bytes{0};
  std::size_t state_bytes{0};

  DevTensor embd;
  float* output_norm{nullptr};
  float* rope_factors{nullptr};
  std::vector<DevLayer> layers;

  // Full-block prompt pass: the rotating pair count of the RoPE factors and
  // the device scratch that holds the pre-formed rotated keys of a chunk.
  std::uint32_t full_rot_pairs{0};
  // kExpertOneIdWrong: the expert id the experts stage computes wrongly
  // (the first row's top id, fixed on the first call).
  std::int32_t inject_expert_id{-1};
  void* full_prefill_scratch{nullptr};
  std::size_t full_prefill_scratch_bytes{0};

  // State: rings of sliding blocks, V-hat planes of full blocks.
  std::vector<Gemma4RingView> rings;        // indexed by block (empty if full)
  std::vector<Gemma4FullPlaneView> planes;  // indexed by block (empty if not)
  std::uint32_t position{0};

  // Scratch (one row).
  float *x{}, *h{}, *q{}, *k{}, *v{}, *attn{}, *o{}, *attn_out{}, *m{},
      *dense{}, *router_in{}, *router_logits{}, *route_w{}, *moe_in{}, *moe{},
      *f{}, *logits{};
  std::int32_t* route_ids{nullptr};
  void* attn_scratch{nullptr};
  std::size_t attn_scratch_bytes{0};
  hipStream_t stream{nullptr};
  superroc::hip::PassPacer pacer;
  EngineTrace trace;
  // Greedy generation: input/output token ids on the device.
  std::uint32_t* gen_tokens{nullptr};
  std::uint32_t gen_capacity{0};
  // Verify (N rows of decode steps): the input ids, the argmax per row and
  // the pre-output-norm hidden row of each verified position.
  static constexpr std::uint32_t kVerifyRows = Engine::kVerifyRows;
  static constexpr std::uint32_t kStepRows = Engine::kStepRows;
  // The prompt pass at hand is a long check: its taps are a check's.
  bool prompt_checks{false};
  std::uint32_t* verify_ids{nullptr};
  std::uint32_t* verify_argmax{nullptr};
  float* verify_hidden{nullptr};
  std::uint32_t verify_rows_done{0};
  const float* verify_logits{nullptr};  // the last pass's, on the device
  // The two-stage head, and its head rows of the last Verify: with them the
  // whole logits of a row are still to compute.
  std::unique_ptr<superroc::hip::split_head::Head> split;
  const float* verify_head_rows{nullptr};
  // Multi-row verify scratch (kVerifyRows rows), made on first batched use.
  float *vx{}, *vh{}, *vq{}, *vk{}, *vv{}, *vattn{}, *vo{}, *vattn_out{}, *vm{},
      *vdense{}, *vrouter_in{}, *vrouter_logits{}, *vroute_w{}, *vmoe_in{},
      *vmoe{}, *vlogits{};
  std::int32_t* vroute_ids{nullptr};
  // Q8_1 scratch for the grouped q/k/v verify, sized for kVerifyRows of
  // the hidden width: m * k codes and m * (k / 32) scales.
  std::int8_t* vqkv_q{nullptr};
  float* vqkv_d{nullptr};
  // Verify cost collection (VerifyStats): boundary events [0] total begin,
  // [1] total end, [2] head begin, [3] head end, then 10 per block (QKV,
  // attention, O, dense, router and experts spans), plus the host copy of
  // the routed ids the distinct-expert count reads.
  static constexpr std::size_t kVEvPerBlock = 10;
  bool vstats_on{false};
  bool vstats_active{false};
  bool vstats_ids_ok{false};
  VerifyStats vstats;
  std::vector<hipEvent_t> vev;
  std::vector<std::int32_t> vids_host;

  [[nodiscard]] hipEvent_t VEv(std::uint32_t block, std::size_t slot) const {
    return vev[4 + static_cast<std::size_t>(block) * kVEvPerBlock + slot];
  }
  void VRec(std::size_t i) {
    if (vstats_active && i < vev.size() && vev[i] != nullptr) {
      (void)hipEventRecord(vev[i], stream);
    }
  }
  void VRecBlock(std::uint32_t block, std::size_t slot) {
    VRec(4 + static_cast<std::size_t>(block) * kVEvPerBlock + slot);
  }
  bool EnsureVerifyEvents() {
    const std::size_t need =
        4 + static_cast<std::size_t>(config.block_count) * kVEvPerBlock;
    if (vev.size() == need) {
      return true;
    }
    for (hipEvent_t ev : vev) {
      if (ev != nullptr) {
        (void)hipEventDestroy(ev);
      }
    }
    vev.assign(need, nullptr);
    for (hipEvent_t& ev : vev) {
      if (hipEventCreate(&ev) != hipSuccess) {
        ev = nullptr;
        for (hipEvent_t old : vev) {
          if (old != nullptr) {
            (void)hipEventDestroy(old);
          }
        }
        vev.clear();
        return false;
      }
    }
    vids_host.assign(static_cast<std::size_t>(config.block_count) *
                         kVerifyRows * config.expert_used_count,
                     0);
    return true;
  }
  /// Fills vstats for a finished Verify of `n` rows at pos0 (the stream is
  /// already synchronised). See VerifyStats for the byte formulas; a failed
  /// ids copy degrades the expert count to no sharing (n * used per block).
  void FillVerifyStats(std::uint32_t n, std::uint32_t pos0, bool batched) {
    VerifyStats s;
    s.rows = n;
    const std::size_t K = config.expert_used_count;
    const std::size_t E = config.expert_count;
    std::uint64_t shared_once = 0;
    std::uint64_t kv = 0;
    for (std::uint32_t il = 0; il < config.block_count; ++il) {
      const DevLayer& l = layers[il];
      shared_once += l.q.bytes + l.k.bytes + l.v.bytes + l.o.bytes +
                     l.gate.bytes + l.up.bytes + l.down.bytes +
                     l.gate_inp.bytes;
      const std::uint64_t row_bytes =
          static_cast<std::uint64_t>(l.kv_heads) * l.head_dim * 2;
      for (std::uint32_t r = 0; r < n; ++r) {
        const std::uint64_t pos = pos0 + r;
        kv +=
            l.full
                ? (pos + 1) * row_bytes
                : 2 * std::min<std::uint64_t>(pos + 1, config.sliding_window) *
                      row_bytes;
      }
    }
    s.shared_bytes = batched ? shared_once : shared_once * n;
    s.head_bytes = batched ? embd.bytes : embd.bytes * n;
    s.kv_bytes = kv;
    std::uint64_t experts = 0;
    std::uint32_t distinct = 0;
    std::vector<char> seen(E);
    for (std::uint32_t il = 0; il < config.block_count; ++il) {
      const DevLayer& l = layers[il];
      const std::uint64_t per_expert =
          E == 0 ? 0 : (l.gate_up_exps.bytes + l.down_exps.bytes) / E;
      std::uint32_t block_distinct = 0;
      if (batched && vstats_ids_ok && E > 0) {
        const std::int32_t* ids =
            vids_host.data() + static_cast<std::size_t>(il) * kVerifyRows * K;
        for (std::uint32_t base = 0; base < n; base += 8) {
          std::fill(seen.begin(), seen.end(), 0);
          const std::uint32_t chunk = std::min<std::uint32_t>(8, n - base);
          for (std::uint32_t i = 0; i < chunk * K; ++i) {
            const std::int32_t id = ids[static_cast<std::size_t>(base) * K + i];
            if (id >= 0 && static_cast<std::size_t>(id) < E &&
                seen[static_cast<std::size_t>(id)] == 0) {
              seen[static_cast<std::size_t>(id)] = 1;
              ++block_distinct;
            }
          }
        }
      } else {
        block_distinct = static_cast<std::uint32_t>(n * K);
      }
      distinct += block_distinct;
      experts += block_distinct * per_expert;
    }
    s.distinct_experts = distinct;
    s.experts_bytes = experts;
    const auto span = [](hipEvent_t a, hipEvent_t b) -> float {
      float ms = 0.0F;
      if (a == nullptr || b == nullptr ||
          hipEventElapsedTime(&ms, a, b) != hipSuccess || !(ms >= 0.0F)) {
        return -1.0F;
      }
      return ms;
    };
    if (vev.size() >= 4) {
      s.total_ms = span(vev[0], vev[1]);
      if (batched) {
        s.head_ms = span(vev[2], vev[3]);
        float shared = 0.0F, kv_ms = 0.0F, exp_ms = 0.0F;
        bool ok = true;
        const auto add = [&](std::uint32_t il, std::size_t a, std::size_t b,
                             float* acc) {
          const float part = span(VEv(il, a), VEv(il, b));
          if (part < 0.0F) {
            ok = false;
          } else {
            *acc += part;
          }
        };
        for (std::uint32_t il = 0; il < config.block_count; ++il) {
          add(il, 0, 1, &shared);
          add(il, 2, 3, &shared);
          add(il, 4, 5, &shared);
          add(il, 6, 7, &shared);
          add(il, 1, 2, &kv_ms);
          add(il, 8, 9, &exp_ms);
        }
        if (ok) {
          s.shared_ms = shared;
          s.kv_ms = kv_ms;
          s.experts_ms = exp_ms;
        }
      }
    }
    vstats = s;
  }

  // One decode step's stage times. Recorded only when GEMMA4_STAGE_TIMES=1,
  // and only on the last step of Generate.
  enum StageId : int {
    kStAttnQkv = 0,
    kStQkRope,
    kStAttn,
    kStOProj,
    kStDense,
    kStRouter,
    kStExperts,
    kStTail,
    kStageCount
  };
  bool stage_armed{false};
  bool stage_pending{false};
  std::uint32_t stage_pos{0};
  std::uint32_t stage_count{0};
  // [0] step begin, [1] step end, [2] head begin, [3] head end, then one
  // begin/end pair per block per stage.
  std::vector<hipEvent_t> stage_ev;

  [[nodiscard]] hipEvent_t StageEv(std::uint32_t block, int stage,
                                   bool end) const {
    const std::size_t i = 4 +
                          (static_cast<std::size_t>(block) *
                               static_cast<std::size_t>(kStageCount) +
                           static_cast<std::size_t>(stage)) *
                              2 +
                          (end ? 1U : 0U);
    return stage_ev[i];
  }
  void RecIdx(std::size_t i) {
    if (stage_armed && i < stage_ev.size() && stage_ev[i] != nullptr) {
      (void)hipEventRecord(stage_ev[i], stream);
    }
  }
  void RecStage(std::uint32_t block, int stage, bool end) {
    if (!stage_armed) {
      return;
    }
    (void)hipEventRecord(StageEv(block, stage, end), stream);
  }
  bool EnsureStageEvents(std::string* error) {
    const std::size_t need = 4 + static_cast<std::size_t>(config.block_count) *
                                     static_cast<std::size_t>(kStageCount) * 2;
    if (stage_ev.size() == need) {
      return true;
    }
    for (hipEvent_t ev : stage_ev) {
      if (ev != nullptr) {
        (void)hipEventDestroy(ev);
      }
    }
    stage_ev.assign(need, nullptr);
    for (hipEvent_t& ev : stage_ev) {
      if (hipEventCreate(&ev) != hipSuccess) {
        ev = nullptr;
        for (hipEvent_t old : stage_ev) {
          if (old != nullptr) {
            (void)hipEventDestroy(old);
          }
        }
        stage_ev.clear();
        if (error != nullptr) {
          *error = HipError("stage event");
        }
        return false;
      }
    }
    return true;
  }
  void PrintStageTimes() const {
    const auto micros = [](hipEvent_t a, hipEvent_t b) -> long long {
      float ms = 0.0F;
      if (hipEventElapsedTime(&ms, a, b) != hipSuccess || !(ms >= 0.0F)) {
        return -1;
      }
      return std::llround(static_cast<double>(ms) * 1000.0);
    };
    static constexpr const char* kNames[kStageCount] = {
        "attn_norm+qkv",  "qk-norm/rope/write",
        "attention",      "o_gemv+post_attn_norm+residual",
        "dense_ffn",      "router",
        "routed_experts", "ffn_tail",
    };
    long long sum = 0;
    bool sum_ok = true;
    for (int s = 0; s < kStageCount; ++s) {
      long long tot = 0;
      for (std::uint32_t il = 0; il < config.block_count; ++il) {
        const long long part =
            micros(StageEv(il, s, false), StageEv(il, s, true));
        if (part < 0) {
          tot = -1;
          break;
        }
        tot += part;
      }
      std::printf("STAGE count %u pos %u %s %lld us\n", stage_count, stage_pos,
                  kNames[s], tot);
      if (tot < 0) {
        sum_ok = false;
      } else {
        sum += tot;
      }
    }
    const long long head = micros(stage_ev[2], stage_ev[3]);
    const long long wall = micros(stage_ev[0], stage_ev[1]);
    if (head < 0) {
      sum_ok = false;
    } else {
      sum += head;
    }
    std::printf("STAGE count %u pos %u head %lld us\n", stage_count, stage_pos,
                head);
    std::printf("STAGE count %u pos %u blocks %u sum %lld us\n", stage_count,
                stage_pos, static_cast<unsigned>(config.block_count),
                sum_ok ? sum : static_cast<long long>(-1));
    std::printf("STAGE count %u pos %u wall %lld us\n", stage_count, stage_pos,
                wall);
    std::fflush(stdout);
  }

  /// One decode step at `position` from the token at d_token (device) or
  /// `token` (host, when d_token is null): embedding, blocks, head,
  /// softcap into `logits` (device). Enqueue only: no host copy, no sync.
  /// Without `head` it ends with the head's input row `h`.
  bool StepCore(const std::uint32_t* d_token, std::uint32_t token,
                std::string* error, bool head = true) {
    const superroc::hip::DirectStep step(stream);
    RecIdx(0);
    chunk_rows = 0;
    const std::size_t H = config.hidden_size;
    if (d_token != nullptr) {
      superroc::hip::LaunchEmbeddingLookup(embd.p, embd.type, d_token, x, H,
                                           stream);
    } else {
      superroc::hip::LaunchEmbeddingLookup(embd.p, embd.type, token, x, H,
                                           stream);
    }
    if (!Check(Gemma4Scale(x, H, EmbeddingScale(static_cast<std::uint32_t>(H)),
                           stream),
               "Gemma4Scale", error)) {
      return false;
    }
    Emit(-1, "inp_scaled", x, H);
    for (std::uint32_t il = 0; il < config.block_count; ++il) {
      if (!Block(il, position, error)) {
        return false;
      }
    }
    // Head begin. The caller records the end after the device argmax so
    // this span can include it.
    RecIdx(2);
    superroc::hip::LaunchRMSNorm(x, output_norm, h, H, config.rms_eps, stream);
    Emit(-1, "result_norm", h, H);
    return !head || FullHead(h, error);
  }

  /// The whole head for one head row `x`, into `logits` (device).
  bool FullHead(const float* row, std::string* error) const {
    superroc::hip::LaunchGEMV(embd.p, embd.type, row, logits, embd.rows,
                              embd.cols, stream);
    return Check(Gemma4Softcap(logits, config.vocab_size,
                               config.final_logit_softcapping, stream),
                 "Gemma4Softcap", error);
  }

  /// This step or pass can use the two-stage head. A trace and an injected
  /// defect look at the whole one.
  bool TwoStage(std::optional<float> slack) const {
    return split != nullptr && slack.has_value() && !trace &&
           options.inject == EngineInject::kNone;
  }

  // Gate calibration (EngineInject): lazily made device copies.
  std::vector<float*> inject_scale_sq;
  float* inject_ones{nullptr};

  /// Block `il`'s ring as the sliding attention reads it.
  Gemma4RingView SlidingRing(std::uint32_t il) const {
    Gemma4RingView ring = rings[il];
    if (options.inject == EngineInject::kWindowOffByOne) {
      ring.window += 1;
    }
    return ring;
  }
  /// The per-expert scale block `il`'s router applies.
  const float* ExpertScale(std::uint32_t il) {
    return options.inject == EngineInject::kExpertScaleTwice
               ? InjectScaleSquared(il)
               : layers[il].down_exps_scale;
  }
  /// Block `il`'s RoPE (full blocks: the frequency factors).
  Gemma4RopeParams FullRope(std::uint32_t il) {
    const bool bad =
        options.inject == EngineInject::kRopeFactorsIgnored && il == 5;
    return {config.rope_freq_base, bad ? InjectOnes() : rope_factors,
            static_cast<std::uint32_t>(layers[il].head_dim),
            bad ? 0U : full_rot_pairs};
  }

  /// A device copy of `n` host floats (kept until the engine is freed).
  float* InjectUpload(const std::vector<float>& host) {
    std::size_t unused = 0;
    float* p = Alloc<float>(host.size(), &unused);
    if (p != nullptr && hipMemcpy(p, host.data(), host.size() * sizeof(float),
                                  hipMemcpyHostToDevice) != hipSuccess) {
      return nullptr;
    }
    return p;
  }
  float* InjectOnes() {
    if (inject_ones == nullptr) {
      inject_ones = InjectUpload(std::vector<float>(512, 1.0F));
    }
    return inject_ones;
  }
  /// The square of block `il`'s per-expert scale.
  float* InjectScaleSquared(std::uint32_t il) {
    inject_scale_sq.resize(config.block_count, nullptr);
    if (inject_scale_sq[il] == nullptr) {
      std::vector<float> s(config.expert_count);
      (void)hipStreamSynchronize(stream);
      if (hipMemcpy(s.data(), layers[il].down_exps_scale,
                    s.size() * sizeof(float),
                    hipMemcpyDeviceToHost) != hipSuccess) {
        return nullptr;
      }
      for (auto& x : s) {
        x *= x;
      }
      inject_scale_sq[il] = InjectUpload(s);
    }
    return inject_scale_sq[il];
  }

  ~Impl() {
    if (stream != nullptr) {
      (void)hipStreamSynchronize(stream);
    }
    for (hipEvent_t ev : stage_ev) {
      if (ev != nullptr) {
        (void)hipEventDestroy(ev);
      }
    }
    for (hipEvent_t ev : vev) {
      if (ev != nullptr) {
        (void)hipEventDestroy(ev);
      }
    }
    for (void* p : allocations) {
      (void)hipFree(p);
    }
    (void)hipFree(tap_prompt);
    (void)hipFree(tap_verify);
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
  }

  template<typename T>
  T* Alloc(std::size_t count, std::size_t* counter) {
    void* p = DevAlloc(count * sizeof(T));
    if (p != nullptr) {
      allocations.push_back(p);
      *counter += count * sizeof(T);
    }
    return static_cast<T*>(p);
  }

  bool Upload(const TensorRef& t, DevTensor* out, std::string* error) {
    out->cols = t.cols;
    out->rows = t.rows;
    out->experts = t.experts;
    if (t.type == GgmlType::kQ8_0_ROCMFPX) {
      // Repacked to Q8_0 (34-byte blocks): the GEMV and expert kernels read
      // Q8_0; the values are equal (CPU reference check, phase 1).
      const std::size_t blocks = t.ElementCount() / 32;
      const std::size_t bytes = blocks * 34;
      auto* dst = static_cast<std::uint8_t*>(DevAlloc(bytes));
      if (dst == nullptr) {
        *error = "device allocation failed for " + std::string(t.name);
        return false;
      }
      allocations.push_back(dst);
      weight_bytes += bytes;
      constexpr std::size_t kBlocksPerChunk = std::size_t{1} << 20;
      std::vector<std::uint8_t> host(kBlocksPerChunk * 34);
      const auto* src = static_cast<const std::uint8_t*>(t.data);
      for (std::size_t b = 0; b < blocks; b += kBlocksPerChunk) {
        const std::size_t nb = std::min(kBlocksPerChunk, blocks - b);
        quant::RepackQ8_0_ROCMFPXToQ8_0(src + b * 33, host.data(), nb);
        if (!DevCopy(dst + b * 34, host.data(), nb * 34)) {
          *error = HipError("upload");
          return false;
        }
      }
      out->p = dst;
      out->type = GgmlType::kQ8_0;
      out->bytes = bytes;
      return true;
    }
    const std::size_t bytes = t.SizeBytes();
    void* dst = DevAlloc(bytes);
    if (dst == nullptr) {
      *error = "device allocation failed for " + std::string(t.name);
      return false;
    }
    allocations.push_back(dst);
    weight_bytes += bytes;
    if (!DevCopy(dst, t.data, bytes)) {
      *error = HipError("upload");
      return false;
    }
    out->p = dst;
    out->type = t.type;
    out->bytes = bytes;
    return true;
  }

  bool UploadVec(const VectorRef& v, float** out, std::string* error) {
    DevTensor t;
    if (!Upload(v.tensor, &t, error)) {
      return false;
    }
    *out = static_cast<float*>(t.p);
    return true;
  }

  /// Set when a traced copy failed: the step then fails instead of handing
  /// stale bytes to the trace.
  bool trace_failed{false};

  /// Trace-only head scratch (every prompt row's final norm and logits; the
  /// engine's own head stays the last row alone). Made on first traced use.
  float* trace_head{nullptr};
  float* trace_logits{nullptr};
  std::uint32_t trace_rows{0};

  bool EnsureTraceHead(std::uint32_t rows, std::string* error) {
    if (trace_head != nullptr && trace_rows >= rows) {
      return true;
    }
    const std::size_t H = config.hidden_size;
    std::size_t unused = 0;
    trace_head = Alloc<float>(static_cast<std::size_t>(rows) * H, &unused);
    trace_logits = Alloc<float>(
        static_cast<std::size_t>(rows) * config.vocab_size, &unused);
    if (trace_head == nullptr || trace_logits == nullptr) {
      if (error != nullptr) {
        *error = "trace head allocation failed";
      }
      return false;
    }
    trace_rows = rows;
    return true;
  }

  void Emit(std::int32_t block, const char* name, const float* dev,
            std::size_t width) {
    if (!trace) {
      return;
    }
    std::vector<float> host(width);
    if (hipStreamSynchronize(stream) != hipSuccess ||
        hipMemcpy(host.data(), dev, width * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      trace_failed = true;
      return;
    }
    trace(block, name, host.data(), width, 1);
  }

  /// The traced copy of `rows` whole rows of width `width`, in row slabs
  /// small enough to bound the staging buffer (the LM head over a full
  /// prompt chunk is gigabytes). Slabs go to the trace in row order, so a
  /// collector that keeps the last row it saw per name ends with the
  /// tensor's true last row.
  void EmitRows(std::int32_t block, const char* name, const float* dev,
                std::size_t width, std::size_t rows) {
    if (!trace || width == 0 || rows == 0) {
      return;
    }
    constexpr std::size_t kSlabFloats = 4u << 20;
    const std::size_t slab_rows =
        std::max<std::size_t>(1, std::min(rows, kSlabFloats / width));
    std::vector<float> host(slab_rows * width);
    for (std::size_t done = 0; done < rows; done += slab_rows) {
      const std::size_t part = std::min(slab_rows, rows - done);
      if (hipStreamSynchronize(stream) != hipSuccess ||
          hipMemcpy(host.data(), dev + done * width,
                    part * width * sizeof(float),
                    hipMemcpyDeviceToHost) != hipSuccess) {
        trace_failed = true;
        return;
      }
      trace(block, name, host.data(), width, part);
    }
  }

  /// The routed expert ids, traced as floats (the CPU reference does too).
  void EmitIds(std::int32_t block, const std::int32_t* dev, std::size_t n) {
    if (!trace) {
      return;
    }
    std::vector<std::int32_t> ids(n);
    if (hipStreamSynchronize(stream) != hipSuccess ||
        hipMemcpy(ids.data(), dev, n * sizeof(std::int32_t),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      trace_failed = true;
      return;
    }
    std::vector<float> as_float(ids.begin(), ids.end());
    trace(block, "ffn_moe_ids", as_float.data(), n, 1);
  }

  static bool Check(Gemma4Status s, const char* what, std::string* error) {
    if (s == Gemma4Status::kOk) {
      return true;
    }
    if (error != nullptr) {
      *error = std::string(what) +
               (s == Gemma4Status::kNotImplemented ? ": not implemented yet"
                : s == Gemma4Status::kNoMemory     ? ": out of memory"
                                                   : ": launch failed");
    }
    return false;
  }

  void Gemv(const DevTensor& t, const float* xin, float* y) {
    if (superroc::hip::IsDenseFp5(t.type)) {
      superroc::hip::DenseFp5Rows(t.p, xin, y, 1, t.rows, t.cols, stream,
                                  "gemma4 projection");
      return;
    }
    superroc::hip::LaunchGEMV(t.p, t.type, xin, y, t.rows, t.cols, stream);
  }

  /// One quantisation of `x`, then one FP4 GEMV per matrix from that slot
  /// (the same kernel LaunchGEMV uses for one matrix). `c` is optional.
  /// Returns false when a matrix is not that type or a launch is refused;
  /// a matrix whose launch already succeeded may be queued, and the caller
  /// repeats every matrix through Gemv.
  bool GemvSlot(const float* x, const DevTensor& a, float* ya,
                const DevTensor& b, float* yb, const DevTensor* c, float* yc) {
    if (x == nullptr || ya == nullptr || yb == nullptr || a.p == nullptr ||
        b.p == nullptr || !superroc::hip::IsRocmFp4(a.type) ||
        b.type != a.type || b.cols != a.cols) {
      return false;
    }
    if (c != nullptr && (yc == nullptr || c->p == nullptr ||
                         c->type != a.type || c->cols != a.cols)) {
      return false;
    }
    const std::size_t k = static_cast<std::size_t>(a.cols);
    if (!superroc::hip::RocmFp4ShapeOk(static_cast<std::size_t>(a.rows), k) ||
        !superroc::hip::RocmFp4ShapeOk(static_cast<std::size_t>(b.rows), k) ||
        (c != nullptr && !superroc::hip::RocmFp4ShapeOk(
                             static_cast<std::size_t>(c->rows), k))) {
      return false;
    }
    constexpr int slot = SUPERROC_FP4_Q8_SLOT_ATTN_NORM;
    const auto part = [](const DevTensor& t, float* y) {
      return superroc::hip::GemvPart{t.p, t.type, y,
                                     static_cast<std::size_t>(t.rows)};
    };
    const superroc::hip::GemvPart parts[3] = {
        part(a, ya), part(b, yb), c != nullptr ? part(*c, yc) : part(b, yb)};
    if (superroc::hip::LaunchGemvParts({parts, c != nullptr ? 3U : 2U}, x, k,
                                       slot, stream)) {
      return true;
    }
    if (!superroc::hip::PrepareRocmFp4Act(x, k, slot, stream) ||
        !superroc::hip::TryLaunchRocmFp4GemvSlot(
            a.type, a.p, slot, ya, static_cast<std::size_t>(a.rows), k,
            stream) ||
        !superroc::hip::TryLaunchRocmFp4GemvSlot(
            b.type, b.p, slot, yb, static_cast<std::size_t>(b.rows), k,
            stream)) {
      return false;
    }
    if (c == nullptr) {
      return true;
    }
    return superroc::hip::TryLaunchRocmFp4GemvSlot(
        c->type, c->p, slot, yc, static_cast<std::size_t>(c->rows), k, stream);
  }

  // Prompt-pass scratch (PromptPassRows rows), made on first use.
  std::uint32_t pf_rows{0};
  float *px{}, *ph{}, *pq{}, *pk{}, *pv{}, *pattn{}, *po{}, *pattn_out{}, *pm{},
      *pdense{}, *prouter_in{}, *prouter_logits{}, *proute_w{}, *pmoe_in{},
      *pmoe{}, *pf{};
  std::int32_t* proute_ids{nullptr};
  void* pq8{nullptr};
  bool pq8_ready{false};        // pq8 holds the input of the last projection
  bool pxh_ready{false};        // pxh does
  bool experts_f16{false};      // the experts' half-precision scratch is held
  std::int32_t* pids{nullptr};  // token ids of a prompt chunk
  __half* pxh{nullptr};  // F32->F16 prompt activations (SUPERROC_G4_F16_PROMPT)
  // Gate, up and GELU rows of PlainFeedForward ([kPlainRows][ff]).
  static constexpr std::uint32_t kPlainRows = 512;
  float *plain_gate{nullptr}, *plain_up{nullptr}, *plain_h{nullptr};
  // Per-row halves pxh holds: the projections' widest reduction, grown to
  // the dense FFN's largest cast width (gate/up take H rows in, down takes
  // feed_forward_length in) when that is wider.
  std::size_t pxh_cols{0};
#if defined(ENGINE_ENABLE_HIP)
  // The NPU's share of the dense FFN, off unless asked for.
  std::unique_ptr<Gemma4Npu> npu_;
  // NPU path's gate, up and GELU rows ([chunk][ff]).
  float *pn_gate{nullptr}, *pn_up{nullptr}, *pn_h{nullptr};
#endif

  // DFlash2 tap capture (EnableTapCapture): the shared-target drafter reads
  // the residual-stream outputs of these blocks, [row][tap][hidden] F32,
  // one prefill chunk and one verify batch.
  std::vector<std::uint32_t> tap_layers;
  float* tap_prompt{nullptr};
  float* tap_verify{nullptr};
  std::uint32_t tap_prompt_rows{0};
  std::uint32_t tap_verify_rows{0};

  // The rows of the last prompt chunk, whose outputs are still in px; none
  // once another pass has run (SaveSnapshotBehind).
  std::uint32_t chunk_begin{0};
  std::uint32_t chunk_rows{0};

  [[nodiscard]] bool SaveState(std::uint32_t P, StateCopy& out,
                               std::string* error_msg) const;

  [[nodiscard]] std::size_t TapIndex(std::uint32_t il) const {
    for (std::size_t i = 0; i < tap_layers.size(); ++i) {
      if (tap_layers[i] == il) {
        return i;
      }
    }
    return tap_layers.size();
  }

  /// Copies the n rows `src` (rows of hidden_size floats, device) into the
  /// capture buffer `dst` ([row][tap][hidden]) at tap index `tap`.
  void CaptureTaps(const float* src, std::size_t tap, std::uint32_t n,
                   float* dst) const {
    const std::size_t H = config.hidden_size;
    const std::size_t width = tap_layers.size() * H;
    for (std::uint32_t r = 0; r < n; ++r) {
      if (hipMemcpyAsync(dst + static_cast<std::size_t>(r) * width + tap * H,
                         src + static_cast<std::size_t>(r) * H,
                         H * sizeof(float), hipMemcpyDeviceToDevice,
                         stream) != hipSuccess) {
        return;
      }
    }
  }

  bool EnableTaps(std::span<const std::uint32_t> layers, std::string* error) {
    std::vector<std::uint32_t> armed;
    for (const std::uint32_t il : layers) {
      if (il >= config.block_count) {
        if (error != nullptr) {
          *error = "tap layer out of range";
        }
        return false;
      }
      armed.push_back(il);
    }
    if (armed.empty()) {
      DisableTaps();
      return true;
    }
    // Already armed for exactly these layers (every fresh prefill arms the
    // same drafter): keep the buffers, a request-scoped reallocation of
    // ~200 MB per prompt would dominate small requests.
    if (tap_prompt != nullptr && tap_verify != nullptr && tap_layers == armed) {
      tap_prompt_rows = 0;
      return true;
    }
    const std::size_t width = armed.size() * config.hidden_size;
    const auto alloc = [&](float** ptr, std::size_t rows, const char* what) {
      if (hipMalloc(ptr, rows * width * sizeof(float)) != hipSuccess) {
        *ptr = nullptr;
        if (error != nullptr) {
          *error = HipError(what);
        }
        return false;
      }
      return true;
    };
    float* prompt = nullptr;
    float* verify = nullptr;
    if (!alloc(&prompt, PromptPassRows(config), "tap prompt capture") ||
        !alloc(&verify, kVerifyRows, "tap verify capture")) {
      (void)hipFree(prompt);
      (void)hipFree(verify);
      return false;
    }
    DisableTaps();
    tap_layers = std::move(armed);
    tap_prompt = prompt;
    tap_verify = verify;
    tap_prompt_rows = 0;
    return true;
  }

  void DisableTaps() noexcept {
    if (tap_prompt != nullptr) {
      (void)hipFree(tap_prompt);
      tap_prompt = nullptr;
    }
    if (tap_verify != nullptr) {
      (void)hipFree(tap_verify);
      tap_verify = nullptr;
    }
    tap_layers.clear();
    tap_prompt_rows = 0;
  }

  static std::size_t Q8TileBytes(std::uint32_t rows, std::size_t k) {
    return static_cast<std::size_t>((rows + 15) / 16) * (k / 32) * 576;
  }

  bool EnsurePrompt(std::string* error) {
    if (pf_rows != 0) {
      return true;
    }
    const std::uint32_t n = PromptPassRows(config);
    const std::size_t H = config.hidden_size;
    std::size_t qw = 0, kvw = 0;
    for (std::uint32_t il = 0; il < config.block_count; ++il) {
      qw = std::max(
          qw, static_cast<std::size_t>(config.num_heads) * config.HeadDim(il));
      kvw = std::max(kvw, static_cast<std::size_t>(config.HeadCountKv(il)) *
                              config.HeadDim(il));
    }
    std::size_t sb = 0;
    const auto rows = [&](std::size_t w) {
      return Alloc<float>(static_cast<std::size_t>(n) * w, &sb);
    };
    px = rows(H);
    ph = rows(H);
    pq = rows(qw);
    pk = rows(kvw);
    pv = rows(kvw);
    pattn = rows(qw);
    po = rows(H);
    pattn_out = rows(H);
    pm = rows(H);
    pdense = rows(H);
    prouter_in = rows(H);
    prouter_logits = rows(std::max<std::size_t>(config.expert_count, 1));
    proute_w = rows(std::max<std::size_t>(config.expert_used_count, 1));
    pmoe_in = rows(H);
    pmoe = rows(H);
    pf = rows(H);
    proute_ids = Alloc<std::int32_t>(
        static_cast<std::size_t>(n) *
            std::max<std::size_t>(config.expert_used_count, 1),
        &sb);
    pq8 = Alloc<std::uint8_t>(Q8TileBytes(n, std::max(qw, H)), &sb);
    pids = Alloc<std::int32_t>(n, &sb);
    pxh_cols =
        std::max({qw, H, static_cast<std::size_t>(config.feed_forward_length)});
    for (void* ptr :
         {static_cast<void*>(px), static_cast<void*>(ph),
          static_cast<void*>(pq), static_cast<void*>(pk),
          static_cast<void*>(pv), static_cast<void*>(pattn),
          static_cast<void*>(po), static_cast<void*>(pattn_out),
          static_cast<void*>(pm), static_cast<void*>(pdense),
          static_cast<void*>(prouter_in), static_cast<void*>(prouter_logits),
          static_cast<void*>(proute_w), static_cast<void*>(pmoe_in),
          static_cast<void*>(pmoe), static_cast<void*>(pf),
          static_cast<void*>(proute_ids), pq8, static_cast<void*>(pids)}) {
      if (ptr == nullptr) {
        if (error != nullptr) {
          *error = "prompt-pass scratch allocation failed";
        }
        return false;
      }
    }
    // The dense feed-forward's part for the longest pass, so that no request
    // has to ask for it when the memory is full. What does not fit now is
    // asked for by the first pass that needs it.
    if (!PlainDense(layers.front())) {
      (void)Gemma4ReserveDensePrefill(
          KernelType(layers.front().gate.type),
          std::min(n, options.max_context), static_cast<std::uint32_t>(H),
          static_cast<std::uint32_t>(config.feed_forward_length));
    }
    // The half-precision route is an extra: what does not fit leaves its part
    // of the pass on the 8-bit route, whose buffers are the ones above.
    if (G4F16PromptMode() >= 1) {
      pxh = Alloc<__half>(static_cast<std::size_t>(n) * pxh_cols, &sb);
      if (pxh == nullptr) {
        (void)hipGetLastError();  // answered here, not an error of a launch
      }
    }
    experts_f16 =
        pxh != nullptr && config.expert_count != 0 && G4F16PromptMode() >= 3 &&
        ::ReserveQwenMoeRoutedF16Scratch(
            static_cast<int>(n), static_cast<int>(config.expert_used_count),
            static_cast<int>(config.expert_count), static_cast<int>(H),
            static_cast<int>(config.expert_feed_forward_length));
#if defined(ENGINE_ENABLE_HIP)
    // The NPU path's gate/up/GELU rows; null leaves the pass on the GPU. Half a
    // gigabyte for the 31B, so only where the NPU is open.
    if (npu_) {
      const std::size_t ff = config.feed_forward_length;
      pn_gate = Alloc<float>(static_cast<std::size_t>(n) * ff, &sb);
      pn_up = Alloc<float>(static_cast<std::size_t>(n) * ff, &sb);
      pn_h = Alloc<float>(static_cast<std::size_t>(n) * ff, &sb);
      if (pn_gate == nullptr || pn_up == nullptr || pn_h == nullptr) {
        pn_gate = nullptr;
        pn_up = nullptr;
        pn_h = nullptr;
      }
    }
#endif
    pf_rows = n;
    return true;
  }

  /// y [n][t.rows] = x [n][t.cols] through t: the int8 WMMA GEMM for the
  /// 4-bit types (Q8_1 activations, the decode GEMV's numerics), else one
  /// GEMV per row. `same_input`: xin holds what the call before this one
  /// converted, so its converted form is used again.
  bool Rows(const DevTensor& t, const float* xin, std::uint32_t n, float* y,
            std::string* error, bool same_input = false) {
    if (!same_input) {
      pq8_ready = false;
      pxh_ready = false;
    }
    if (t.type == GgmlType::kQ4_0_ROCMFP4 ||
        t.type == GgmlType::kQ4_0_ROCMFP4_FAST) {
      // Half-precision route: ROCmFP4 weights dequantized in LDS against F16
      // activations, F32 out, on the caller's stream, no full drains.
      // Every row count takes it, so that a row does not depend on where its
      // pass started or ended; a declined shape or a failed cast falls back to
      // the 8-bit route.
      if (pxh != nullptr) {
        bool ok = false;
        try {
          if (!pxh_ready) {
            superroc::hip::LaunchFloatToFp16(
                xin, pxh, static_cast<std::size_t>(n) * t.cols, stream);
            pxh_ready = true;
          }
          const bool fast = t.type == GgmlType::kQ4_0_ROCMFP4_FAST;
          const int km = G4F16KernelMode();
          // SUPERROC_G4_DOWN_ORDER: the down-type projections (k > m) take
          // an explicit GridTile order (every order returns the same bits);
          // unset = the launcher default, byte for byte today.
          const std::uint32_t down_order =
              G4DownOrder() != ::superroc::models::qwen38_flash_next::rocm::
                                   kTokGroupDefault &&
                      t.cols > t.rows
                  ? G4DownOrder()
                  : ::superroc::models::qwen38_flash_next::rocm::
                        kTokGroupDefault;
          // SUPERROC_G4_F16_KERNEL: the register-weight tile over the same
          // F16 activations when every dimension is a whole tile multiple;
          // any other value, shape or kernel stays on Fp4DenseF16Gemm. The
          // register tile takes the same GridTile order (its trailing
          // kernel argument) the dense kernel takes here:
          // SUPERROC_G4_DOWN_ORDER for the down-type calls (cols > rows), 1 for
          // the wide ones.
          ok = km != 0 && (n % 128) == 0 && (t.rows % 256) == 0 &&
                       (t.cols % 256) == 0
                   ? ::superroc::models::qwen38_flash_next::rocm::
                         Fp4DenseRegF16Gemm(
                             t.p, pxh, y, n, t.rows, t.cols, fast, stream,
                             km == 1,
                             down_order !=
                                     ::superroc::models::qwen38_flash_next::
                                         rocm::kTokGroupDefault
                                 ? down_order
                                 : 1u)
                   : ::superroc::models::qwen38_flash_next::rocm::
                         Fp4DenseF16Gemm(t.p, pxh, y, n, t.rows, t.cols, fast,
                                         stream, down_order);
        } catch (const std::exception&) {
          ok = false;
        }
        if (ok) {
          return true;
        }
      }
      // The rocm_fp4 launchers use the default stream. Unless the whole pass
      // runs there, drain ours first and wait for theirs after.
      const bool one_queue = stream == nullptr;
      const int qt = t.type == GgmlType::kQ4_0_ROCMFP4
                         ? SUPERROC_FP4_Q4_0_ROCMFP4
                         : SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
      int rc = one_queue || hipStreamSynchronize(stream) == hipSuccess
                   ? SUPERROC_FP4_OK
                   : SUPERROC_FP4_ERR_HIP;
      if (rc == SUPERROC_FP4_OK && !(one_queue && pq8_ready)) {
        rc = superroc_fp4_wmma_quant(xin, nullptr, nullptr, pq8,
                                     static_cast<int>(n),
                                     static_cast<int>(t.cols));
        pq8_ready = rc == SUPERROC_FP4_OK;
      }
      if (rc == SUPERROC_FP4_OK) {
        rc = superroc_fp4_wmma_gemm_dense(
            qt, t.p, pq8, y, static_cast<int>(t.cols), static_cast<int>(t.rows),
            static_cast<int>(n));
      }
      if (rc == SUPERROC_FP4_OK && !one_queue &&
          hipStreamSynchronize(nullptr) != hipSuccess) {
        rc = SUPERROC_FP4_ERR_HIP;
      }
      if (rc != SUPERROC_FP4_OK) {
        if (error != nullptr) {
          *error = "prompt GEMM failed";
        }
        return false;
      }
      return true;
    }
    if (PlainQuant(t.type) && pxh != nullptr) {
      if (!pxh_ready) {
        superroc::hip::LaunchFloatToFp16(
            xin, pxh, static_cast<std::size_t>(n) * t.cols, stream);
        pxh_ready = true;
      }
      if (superroc::hip::IsDenseFp5(t.type)) {
        superroc::hip::DenseFp5Prompt(t.p, pxh, y, n, t.rows, t.cols, stream,
                                      "gemma4 prompt projection");
        return true;
      }
      superroc::hip::LaunchBatchedQuantGEMMFp16(
          t.type, t.p, pxh, y, n, static_cast<std::size_t>(t.rows),
          static_cast<std::size_t>(t.cols), stream);
      return true;
    }
    // 8-bit weights: the same half-precision activations through the dense
    // 8-bit GEMM, for every row count.
    if (t.type == GgmlType::kQ8_0 && pxh != nullptr) {
      bool ok = false;
      try {
        if (!pxh_ready) {
          superroc::hip::LaunchFloatToFp16(
              xin, pxh, static_cast<std::size_t>(n) * t.cols, stream);
          pxh_ready = true;
        }
        ok = ::superroc::models::qwen38_flash_next::rocm::DenseF16Gemm(
            t.p, pxh, y, n, t.rows, t.cols, stream);
      } catch (const std::exception&) {
        ok = false;
      }
      if (ok) {
        return true;
      }
    }
    for (std::uint32_t r = 0; r < n; ++r) {
      Gemv(t, xin + static_cast<std::size_t>(r) * t.cols,
           y + static_cast<std::size_t>(r) * t.rows);
    }
    return true;
  }

  [[nodiscard]] static bool PlainDense(const DevLayer& l) {
    return PlainQuant(l.gate.type) || PlainQuant(l.up.type) ||
           PlainQuant(l.down.type) || l.gate.type != l.up.type ||
           l.gate.type != l.down.type;
  }

  /// The dense feed-forward one product at a time, for a layer that holds a
  /// K-quant or more than one number format: out [n][H] = down(gelu(gate(in)) *
  /// up(in)). A prompt pass takes the GEMM route of Rows, a reply step the GEMV
  /// route.
  bool PlainFeedForward(const DevLayer& l, const float* in, std::uint32_t n,
                        float* out, bool prompt, std::string* error) {
    const std::size_t ff = config.feed_forward_length;
    if (plain_h == nullptr) {
      std::size_t bytes = 0;
      // One allocation leaves no partial planes behind when a request retries.
      const std::size_t plane = kPlainRows * ff;
      float* const scratch = Alloc<float>(3 * plane, &bytes);
      if (scratch == nullptr) {
        if (error != nullptr) {
          *error = "device allocation failed for the feed-forward rows";
        }
        return false;
      }
      plain_gate = scratch;
      plain_up = scratch + plane;
      plain_h = scratch + 2 * plane;
    }
    for (std::uint32_t first = 0; first < n; first += kPlainRows) {
      const std::uint32_t rows = std::min(kPlainRows, n - first);
      const float* const x = in + std::size_t{first} * l.gate.cols;
      float* const y = out + std::size_t{first} * l.down.rows;
      if (prompt) {
        if (!Rows(l.gate, x, rows, plain_gate, error) ||
            !Rows(l.up, x, rows, plain_up, error, /*same_input=*/true)) {
          return false;
        }
      } else {
        GemvVerifyRows(l.gate, x, rows, plain_gate);
        GemvVerifyRows(l.up, x, rows, plain_up);
      }
      if (!Gemma4GeluRows(plain_gate, plain_up, plain_h, rows * ff, stream)) {
        *error = "Gemma4GeluRows: launch failed";
        return false;
      }
      if (prompt) {
        if (!Rows(l.down, plain_h, rows, y, error)) {
          return false;
        }
      } else {
        GemvVerifyRows(l.down, plain_h, rows, y);
      }
    }
    return true;
  }

  [[nodiscard]] static bool CapturesPrompt() {
    const char* dir = ::getenv("SUPERROC_G4_PROMPT_CAPTURE");
    return dir != nullptr && dir[0] != '\0';
  }

  /// Diagnostic-only prompt capture: when SUPERROC_G4_PROMPT_CAPTURE=DIR
  /// is set, appends the rows at absolute positions >=
  /// SUPERROC_G4_PROMPT_CAPTURE_FROM to DIR/b<il>-<stage>.f32 (float32,
  /// absolute order) for stages pattn (attention output before the output
  /// projection), pattn_out (after the attention residual) and pf (the
  /// dense/expert sum before the post-ffn norm), plus pq, pk and pv (the
  /// q, k and v rows of the block as they stand at its end; pv only on
  /// sliding blocks). Reads device memory only;
  /// no effect on numerics, none when the variable is unset.
  void CapturePromptBlock(std::uint32_t il, std::uint32_t pos0,
                          std::uint32_t n) {
    if (!CapturesPrompt()) {
      return;
    }
    const char* dir = ::getenv("SUPERROC_G4_PROMPT_CAPTURE");
    std::uint32_t cut = 0;
    if (const char* from = ::getenv("SUPERROC_G4_PROMPT_CAPTURE_FROM")) {
      if (from[0] != '\0') {
        cut = static_cast<std::uint32_t>(::strtoul(from, nullptr, 10));
      }
    }
    std::uint32_t start = 0;
    if (cut > pos0) {
      if (cut >= pos0 + n) {
        return;
      }
      start = cut - pos0;
    }
    const std::uint32_t keep = n - start;
    if (keep == 0) {
      return;
    }
    const std::size_t H = config.hidden_size;
    const std::size_t qw =
        static_cast<std::size_t>(config.num_heads) * config.HeadDim(il);
    if (qw == 0 || H == 0) {
      return;
    }
    if (hipStreamSynchronize(stream) != hipSuccess) {
      return;
    }
    const std::string prefix =
        std::string(dir) + "/b" + std::to_string(il) + "-";
    auto append_rows = [&](const char* stage, const float* dev,
                           std::size_t width) {
      if (dev == nullptr || width == 0) {
        return;
      }
      std::vector<float> host(static_cast<std::size_t>(n) * width);
      if (hipMemcpy(host.data(), dev,
                    static_cast<std::size_t>(n) * width * sizeof(float),
                    hipMemcpyDeviceToHost) != hipSuccess) {
        return;
      }
      const std::string path = prefix + stage + ".f32";
      FILE* f = std::fopen(path.c_str(), "ab");
      if (f == nullptr) {
        return;
      }
      const float* first =
          host.data() + static_cast<std::size_t>(start) * width;
      std::fwrite(first, sizeof(float), static_cast<std::size_t>(keep) * width,
                  f);
      std::fclose(f);
    };
    append_rows("pattn", pattn, qw);
    append_rows("pattn_out", pattn_out, H);
    if (config.expert_count != 0) {
      // pf holds the dense+expert sum only on a routed model.
      append_rows("pf", pf, H);
    }
    const std::size_t kw =
        static_cast<std::size_t>(config.HeadCountKv(il)) * config.HeadDim(il);
    append_rows("pq", pq, qw);
    append_rows("pk", pk, kw);
    if (!layers[il].full) {
      append_rows("pv", pv, kw);
    }
  }

  /// The attention of a prompt block: pq, pk and a sliding block's pv hold the
  /// n rows' projections, pattn gets the outputs (F16 with `half`). Runs in
  /// parts of kAttentionRows, each written into the session's rows and read
  /// before the next one: a sliding block's ring holds no more.
  bool AttendRows(std::uint32_t il, std::uint32_t pos0, std::uint32_t n,
                  bool half, std::string* error) {
    const DevLayer& l = layers[il];
    const auto heads = static_cast<std::uint32_t>(config.num_heads);
    const std::size_t qw = static_cast<std::size_t>(heads) * l.head_dim;
    const std::size_t kw = static_cast<std::size_t>(l.kv_heads) * l.head_dim;
    const float eps = config.rms_eps;
    for (std::uint32_t at = 0; at < n; at += kAttentionRows) {
      const std::uint32_t m = std::min(n - at, kAttentionRows);
      const std::uint32_t pos = pos0 + at;
      float* const q = pq + at * qw;
      float* const k = pk + at * kw;
      float* const y = half ? reinterpret_cast<float*>(
                                  reinterpret_cast<__half*>(pattn) + at * qw)
                            : pattn + at * qw;
      if (l.full) {
        const Gemma4RopeParams rope = FullRope(il);
        if (!Check(Gemma4QkNormRopeWriteFull(q, k, l.q_norm, eps, rope, pos, m,
                                             heads, planes[il], stream),
                   "Gemma4QkNormRopeWriteFull", error) ||
            !Check(Gemma4AttnFullPrefill(
                       q, planes[il], l.k_norm, rope, pos, m, heads, y,
                       rope.factors == rope_factors ? full_prefill_scratch
                                                    : nullptr,
                       full_prefill_scratch_bytes, full_rot_pairs, stream,
                       G4LeanAttention(), half),
                   "Gemma4AttnFullPrefill", error)) {
          return false;
        }
        continue;
      }
      const Gemma4RopeParams rope{config.rope_freq_base_swa, nullptr,
                                  static_cast<std::uint32_t>(l.head_dim)};
      if (!Check(Gemma4QkNormRopeWriteSliding(q, k, pv + at * kw, l.q_norm,
                                              l.k_norm, eps, rope, pos, m,
                                              heads, rings[il], stream),
                 "Gemma4QkNormRopeWriteSliding", error) ||
          !Check(Gemma4AttnSlidingPrefill(q, rings[il], pos, m, heads, y,
                                          stream, G4LeanAttention(), half),
                 "Gemma4AttnSlidingPrefill", error)) {
        return false;
      }
    }
    return true;
  }

  /// One block over n rows at positions pos0 .. pos0+n-1 (the prompt pass,
  /// PHASE2-SPEC 3.5); px holds the input rows and receives the output rows.
  bool BlockRows(std::uint32_t il, std::uint32_t pos0, std::uint32_t n,
                 std::string* error) {
    const DevLayer& l = layers[il];
    const std::size_t H = config.hidden_size;
    const std::size_t nq = config.num_heads;
    const float eps = config.rms_eps;
    const bool routed = config.expert_count != 0;
    const bool tails = routed && G4PromptTails();
    const auto fp4 = [](GgmlType t) {
      return t == GgmlType::kQ4_0_ROCMFP4 || t == GgmlType::kQ4_0_ROCMFP4_FAST;
    };
    bool no_npu = true;
#if defined(ENGINE_ENABLE_HIP)
    no_npu = npu_ == nullptr;
#endif
    const bool full_keys = !l.full || (FullRope(il).factors == rope_factors &&
                                       full_prefill_scratch != nullptr);
    if (G4HalfRows() && routed && tails && G4LeanAttention() &&
        G4F16PromptMode() >= 3 && experts_f16 && pxh != nullptr && no_npu &&
        !trace && !CapturesPrompt() && fp4(l.q.type) && fp4(l.k.type) &&
        fp4(l.o.type) && (l.full || fp4(l.v.type)) && fp4(l.gate.type) &&
        fp4(l.up.type) && fp4(l.down.type) && (H % 256) == 0 &&
        (config.feed_forward_length % 64) == 0 && full_keys &&
        config.feed_forward_length <= pxh_cols) {
      return BlockRowsHalf(il, pos0, n, error);
    }
    superroc::hip::LaunchBatchedRMSNorm(px, l.attn_norm, ph, nullptr, n, H, eps,
                                        stream);
    EmitRows(il, "attn_norm", ph, H, n);
    if (!Rows(l.q, ph, n, pq, error) || !Rows(l.k, ph, n, pk, error, true)) {
      return false;
    }
    if ((!l.full && !Rows(l.v, ph, n, pv, error, true)) ||
        !AttendRows(il, pos0, n, false, error)) {
      return false;
    }
    const std::size_t qw = nq * static_cast<std::size_t>(l.head_dim);
    const std::size_t kw = static_cast<std::size_t>(l.kv_heads) * l.head_dim;
    EmitRows(il, "Qcur_pos", pq, qw, n);
    if (!l.full) {
      // A full block's K projection holds the V-hat after the write (K is
      // formed on read), not the rope'd keys a trace of this name compares.
      EmitRows(il, "Kcur_pos", pk, kw, n);
    }
    EmitRows(il, "kqv_out", pattn, qw, n);
    if (!Rows(l.o, pattn, n, po, error)) {
      return false;
    }
    // On a routed model one launch each runs the steps after the attention and
    // after the experts, with the arithmetic of the launches they replace; the
    // rows cross memory about half as often. A dense model keeps the launches.
    if (tails) {
      if (!Check(Gemma4AttnTailRows(
                     po, px, l.post_attention_norm, l.ffn_norm,
                     l.gate_inp_scale, 1.0F / std::sqrt(static_cast<float>(H)),
                     l.pre_ffw_norm_2, eps, H, n, trace ? ph : nullptr,
                     pattn_out, pm, prouter_in, pmoe_in, stream),
                 "Gemma4AttnTailRows", error)) {
        return false;
      }
    } else {
      superroc::hip::LaunchBatchedRMSNorm(po, l.post_attention_norm, ph,
                                          nullptr, n, H, eps, stream);
      superroc::hip::LaunchBatchedResidualAdd(ph, px, pattn_out, n, H, stream);
    }
    EmitRows(il, "attn_post_norm", ph, H, n);
    EmitRows(il, "attn_out", pattn_out, H, n);

    if (!tails) {
      superroc::hip::LaunchBatchedRMSNorm(pattn_out, l.ffn_norm, pm, nullptr, n,
                                          H, eps, stream);
    }
    bool npu_done = false;
#if defined(ENGINE_ENABLE_HIP)
    // The NPU holds the first channels of gate and up; the GPU the
    // rest, then the same activation and the whole down. Down's
    // share is a second step, not built here.
    if (npu_ && pn_gate != nullptr && pn_up != nullptr && pn_h != nullptr &&
        npu_->GateUp(il, pm, pn_gate, pn_up, n)) {
      const std::size_t ff = config.feed_forward_length;
      const std::size_t elems = static_cast<std::size_t>(n) * ff;
      if (!Gemma4GeluRows(pn_gate, pn_up, pn_h, elems, stream) ||
          !Rows(l.down, pn_h, n, pdense, error)) {
        return false;
      }
      npu_done = true;
    }
#endif
    const bool plain = !npu_done && PlainDense(l);
    if (plain && !PlainFeedForward(l, pm, n, pdense, /*prompt=*/true, error)) {
      return false;
    }
    if (!npu_done && !plain &&
        !Check(Gemma4DenseGeluPrefill(
                   KernelType(l.gate.type), l.gate.p, l.up.p, l.down.p, pm, n,
                   static_cast<std::uint32_t>(H),
                   static_cast<std::uint32_t>(config.feed_forward_length),
                   pdense, stream, G4F16PromptMode() >= 2 ? pxh : nullptr,
                   pxh_cols, G4F16KernelMode(), G4DownOrder()),
               "Gemma4DenseGeluPrefill", error)) {
      return false;
    }
    if (routed) {
      superroc::hip::LaunchBatchedRMSNorm(pdense, l.post_ffw_norm_1, pm,
                                          nullptr, n, H, eps, stream);

      const std::size_t E = config.expert_count;
      const std::size_t K = config.expert_used_count;
      if (!tails &&
          !Check(Gemma4RouterInput(pattn_out, l.gate_inp_scale,
                                   1.0F / std::sqrt(static_cast<float>(H)), eps,
                                   H, n, prouter_in, stream),
                 "Gemma4RouterInput", error)) {
        return false;
      }
      // One batched F32 router product for the chunk (was one GEMV per row).
      if (!Check(Gemma4RouterLogitsRows(prouter_in,
                                        static_cast<const float*>(l.gate_inp.p),
                                        static_cast<std::uint32_t>(H),
                                        static_cast<std::uint32_t>(E), n,
                                        prouter_logits, stream, pos0),
                 "Gemma4RouterLogitsRows", error)) {
        return false;
      }
      if (!Check(Gemma4RouteRows(prouter_logits, l.down_exps_scale, n,
                                 static_cast<std::uint32_t>(E),
                                 static_cast<std::uint32_t>(K), proute_ids,
                                 proute_w, stream),
                 "Gemma4RouteRows", error)) {
        return false;
      }
      if (!tails) {
        superroc::hip::LaunchBatchedRMSNorm(
            pattn_out, l.pre_ffw_norm_2, pmoe_in, nullptr, n, H, eps, stream);
      }
      if (!Check(
              Gemma4ExpertGeluPrefill(
                  KernelType(l.gate_up_exps.type), l.gate_up_exps.p,
                  l.down_exps.p, pmoe_in, proute_ids, proute_w, n,
                  static_cast<std::uint32_t>(K), static_cast<std::uint32_t>(E),
                  static_cast<std::uint32_t>(H),
                  static_cast<std::uint32_t>(config.expert_feed_forward_length),
                  pmoe, stream, experts_f16),
              "Gemma4ExpertGeluPrefill", error)) {
        return false;
      }
      if (tails) {
        // The sum of both branches and its norm are written for a trace only.
        if (!Check(
                Gemma4FfnTailRows(pmoe, pm, pattn_out, l.post_ffw_norm_2,
                                  l.post_ffw_norm, l.layer_output_scale, eps, H,
                                  n, nullptr, CapturesPrompt() ? pf : nullptr,
                                  trace ? ph : nullptr, px, stream),
                "Gemma4FfnTailRows", error)) {
          return false;
        }
      } else {
        superroc::hip::LaunchBatchedRMSNorm(pmoe, l.post_ffw_norm_2, pmoe_in,
                                            nullptr, n, H, eps, stream);
        superroc::hip::LaunchBatchedResidualAdd(pm, pmoe_in, pf, n, H, stream);
        superroc::hip::LaunchBatchedRMSNorm(pf, l.post_ffw_norm, ph, nullptr, n,
                                            H, eps, stream);
      }
    } else {
      // Dense: the block FFN is the GELU branch alone, its output normed
      // with post_ffw_norm (no routed sum, no intermediate norms).
      superroc::hip::LaunchBatchedRMSNorm(pdense, l.post_ffw_norm, ph, nullptr,
                                          n, H, eps, stream);
    }
    EmitRows(il, "ffn_post_norm", ph, H, n);
    if (!tails && !Check(Gemma4AddScale(ph, pattn_out, l.layer_output_scale,
                                        n * H, px, stream),
                         "Gemma4AddScale", error)) {
      return false;
    }
    EmitRows(il, "l_out", px, H, n);
    if (!tap_layers.empty()) {
      const std::size_t tap = TapIndex(il);
      if (tap < tap_layers.size()) {
        CaptureTaps(px, tap, n, prompt_checks ? tap_verify : tap_prompt);
        if (il == tap_layers.back()) {
          (prompt_checks ? tap_verify_rows : tap_prompt_rows) = n;
        }
      }
    }
    if (hipGetLastError() != hipSuccess) {
      if (error != nullptr) {
        *error = HipError("prompt block launch");
      }
      return false;
    }
    CapturePromptBlock(il, pos0, n);
    return true;
  }

  /// BlockRows of a routed block with 16-bit rows between the kernels, in the
  /// buffers of the F32 path; `px`, the attention sum and the router input stay
  /// F32.
  bool BlockRowsHalf(std::uint32_t il, std::uint32_t pos0, std::uint32_t n,
                     std::string* error) {
    const DevLayer& l = layers[il];
    const std::size_t H = config.hidden_size;
    const std::size_t nq = config.num_heads;
    const float eps = config.rms_eps;
    if (!Check(Gemma4NormRowsHalf(px, l.attn_norm, eps, H, n, pxh, stream),
               "Gemma4NormRowsHalf", error)) {
      return false;
    }
    pxh_ready = true;
    if (!Rows(l.q, px, n, pq, error, true) ||
        !Rows(l.k, px, n, pk, error, true)) {
      return false;
    }
    if ((!l.full && !Rows(l.v, px, n, pv, error, true)) ||
        !AttendRows(il, pos0, n, true, error)) {
      return false;
    }
    const std::size_t qw = nq * static_cast<std::size_t>(l.head_dim);
    const bool fast_o = l.o.type == GgmlType::kQ4_0_ROCMFP4_FAST;
    if (!Gemma4HalfGemm(l.o.p, reinterpret_cast<const __half*>(pattn),
                        reinterpret_cast<__half*>(po), ph, n,
                        static_cast<std::uint32_t>(H),
                        static_cast<std::uint32_t>(qw), fast_o, stream)) {
      if (error != nullptr) {
        *error = "Gemma4HalfGemm: launch failed";
      }
      return false;
    }
    if (!Check(Gemma4AttnTailRowsHalf(
                   reinterpret_cast<const __half*>(po), px,
                   l.post_attention_norm, l.ffn_norm, l.gate_inp_scale,
                   1.0F / std::sqrt(static_cast<float>(H)), l.pre_ffw_norm_2,
                   eps, H, n, pattn_out, reinterpret_cast<__half*>(pm),
                   prouter_in, reinterpret_cast<__half*>(pmoe_in), stream),
               "Gemma4AttnTailRowsHalf", error)) {
      return false;
    }
    if (!Check(Gemma4DenseGeluPrefillHalf(
                   KernelType(l.gate.type), l.gate.p, l.up.p, l.down.p,
                   reinterpret_cast<const __half*>(pm), n,
                   static_cast<std::uint32_t>(H),
                   static_cast<std::uint32_t>(config.feed_forward_length), pxh,
                   reinterpret_cast<__half*>(pdense), ph, stream),
               "Gemma4DenseGeluPrefillHalf", error)) {
      return false;
    }
    pxh_ready = false;
    const std::size_t E = config.expert_count;
    const std::size_t K = config.expert_used_count;
    if (!Check(Gemma4RouterLogitsRows(
                   prouter_in, static_cast<const float*>(l.gate_inp.p),
                   static_cast<std::uint32_t>(H), static_cast<std::uint32_t>(E),
                   n, prouter_logits, stream, pos0),
               "Gemma4RouterLogitsRows", error)) {
      return false;
    }
    if (!Check(Gemma4RouteRows(prouter_logits, l.down_exps_scale, n,
                               static_cast<std::uint32_t>(E),
                               static_cast<std::uint32_t>(K), proute_ids,
                               proute_w, stream),
               "Gemma4RouteRows", error)) {
      return false;
    }
    if (!Check(
            Gemma4ExpertGeluPrefill(
                KernelType(l.gate_up_exps.type), l.gate_up_exps.p,
                l.down_exps.p, nullptr, proute_ids, proute_w, n,
                static_cast<std::uint32_t>(K), static_cast<std::uint32_t>(E),
                static_cast<std::uint32_t>(H),
                static_cast<std::uint32_t>(config.expert_feed_forward_length),
                pmoe, stream, experts_f16,
                reinterpret_cast<const __half*>(pmoe_in)),
            "Gemma4ExpertGeluPrefill", error)) {
      return false;
    }
    if (!Check(Gemma4FfnTailRowsHalf(
                   pmoe, reinterpret_cast<const __half*>(pdense), pattn_out,
                   l.post_ffw_norm_1, l.post_ffw_norm_2, l.post_ffw_norm,
                   l.layer_output_scale, eps, H, n, px, stream),
               "Gemma4FfnTailRowsHalf", error)) {
      return false;
    }
    if (!tap_layers.empty()) {
      const std::size_t tap = TapIndex(il);
      if (tap < tap_layers.size()) {
        CaptureTaps(px, tap, n, prompt_checks ? tap_verify : tap_prompt);
        if (il == tap_layers.back()) {
          (prompt_checks ? tap_verify_rows : tap_prompt_rows) = n;
        }
      }
    }
    if (hipGetLastError() != hipSuccess) {
      if (error != nullptr) {
        *error = HipError("prompt block launch");
      }
      return false;
    }
    CapturePromptBlock(il, pos0, n);
    return true;
  }

  /// One block for the row at position `pos`; x holds the block input and
  /// receives its output.
  bool Block(std::uint32_t il, std::uint32_t pos, std::string* error) {
    const DevLayer& l = layers[il];
    const auto b = static_cast<std::int32_t>(il);
    const std::size_t H = config.hidden_size;
    const std::size_t nq = config.num_heads;
    const std::size_t d = l.head_dim;
    const float eps = config.rms_eps;

    RecStage(il, kStAttnQkv, false);
    superroc::hip::LaunchRMSNorm(x, l.attn_norm, h, H, eps, stream);
    Emit(b, "attn_norm", h, H);
    // Q and K (and V on a sliding block) share one quantisation of h.
    if (!GemvSlot(h, l.q, q, l.k, k, l.full ? nullptr : &l.v,
                  l.full ? nullptr : v)) {
      Gemv(l.q, h, q);
      Gemv(l.k, h, k);
      if (!l.full) {
        Gemv(l.v, h, v);
      }
    }
    Emit(b, "Qcur", q, nq * d);
    Emit(b, "Kcur", k, l.kv_heads * d);
    if (l.full) {
      RecStage(il, kStAttnQkv, true);
      RecStage(il, kStQkRope, false);
      const Gemma4RopeParams rope = FullRope(il);
      if (!Check(Gemma4QkNormRopeWriteFull(q, k, l.q_norm, eps, rope, pos, 1,
                                           static_cast<std::uint32_t>(nq),
                                           planes[il], stream),
                 "Gemma4QkNormRopeWriteFull", error)) {
        return false;
      }
      Emit(b, "Qcur_pos", q, nq * d);
      Emit(b, "Vcur_normed", k, l.kv_heads * d);
      RecStage(il, kStQkRope, true);
      RecStage(il, kStAttn, false);
      if (!Check(Gemma4AttnFullDecode(q, planes[il], l.k_norm, rope, pos,
                                      static_cast<std::uint32_t>(nq), attn,
                                      attn_scratch, attn_scratch_bytes, stream),
                 "Gemma4AttnFullDecode", error)) {
        return false;
      }
      RecStage(il, kStAttn, true);
    } else {
      RecStage(il, kStAttnQkv, true);
      RecStage(il, kStQkRope, false);
      const Gemma4RopeParams rope{config.rope_freq_base_swa, nullptr,
                                  static_cast<std::uint32_t>(d)};
      const std::size_t vw = l.kv_heads * d;
      std::vector<float> raw_v;
      if (options.inject == EngineInject::kVNormSkipped) {
        raw_v.resize(vw);
        (void)hipStreamSynchronize(stream);
        (void)hipMemcpy(raw_v.data(), v, vw * sizeof(float),
                        hipMemcpyDeviceToHost);
      }
      if (!Check(Gemma4QkNormRopeWriteSliding(
                     q, k, v, l.q_norm, l.k_norm, eps, rope, pos, 1,
                     static_cast<std::uint32_t>(nq), rings[il], stream),
                 "Gemma4QkNormRopeWriteSliding", error)) {
        return false;
      }
      if (!raw_v.empty()) {
        // Overwrite this row's stored V with the un-normed projection.
        std::vector<std::uint16_t> half(vw);
        for (std::size_t i = 0; i < vw; ++i) {
          half[i] = quant::FloatToFp16(raw_v[i]);
        }
        (void)hipStreamSynchronize(stream);
        (void)RingCopy(reinterpret_cast<std::uint8_t*>(rings[il].v),
                       reinterpret_cast<std::uint8_t*>(half.data()), pos, 1,
                       rings[il].rows, vw * sizeof(std::uint16_t), false);
      }
      const Gemma4RingView ring = SlidingRing(il);
      Emit(b, "Qcur_pos", q, nq * d);
      Emit(b, "Kcur_pos", k, l.kv_heads * d);
      Emit(b, "Vcur_normed", v, l.kv_heads * d);
      RecStage(il, kStQkRope, true);
      RecStage(il, kStAttn, false);
      if (!Check(Gemma4AttnSlidingDecode(
                     q, ring, pos, static_cast<std::uint32_t>(nq), attn,
                     attn_scratch, attn_scratch_bytes, stream),
                 "Gemma4AttnSlidingDecode", error)) {
        return false;
      }
      RecStage(il, kStAttn, true);
    }
    Emit(b, "kqv_out", attn, nq * d);
    RecStage(il, kStOProj, false);
    Gemv(l.o, attn, o);
    const bool routed = config.expert_count != 0;
    // Attention tail in one launch (bit-identical to the shared norm,
    // residual and router-input kernels): post-attention norm + residual
    // into attn_out, then from one square sum the dense FFN input (m), the
    // router input and the routed-expert input (moe_in). A dense block has
    // no router or routed experts, so it runs the three unfused kernels the
    // fused tail matches bit for bit.
    const bool tracing = static_cast<bool>(trace);
    if (routed) {
      if (!Check(Gemma4AttnTail(o, x, l.post_attention_norm,
                                options.inject == EngineInject::kFfnNormSwapped
                                    ? l.pre_ffw_norm_2
                                    : l.ffn_norm,
                                l.gate_inp_scale,
                                1.0F / std::sqrt(static_cast<float>(H)),
                                l.pre_ffw_norm_2, eps, H, tracing ? h : nullptr,
                                attn_out, m, router_in, moe_in, stream),
                 "Gemma4AttnTail", error)) {
        return false;
      }
    } else {
      if (tracing || !superroc::hip::LaunchResidualNorm(
                         {.hidden = x,
                          .sum = attn_out,
                          .add = o,
                          .add_weight = l.post_attention_norm,
                          .weight = l.ffn_norm,
                          .out = m,
                          .dim = H,
                          .add_eps = eps,
                          .eps = eps,
                          .slot = -1},
                         stream)) {
        superroc::hip::LaunchRMSNorm(o, l.post_attention_norm, h, H, eps,
                                     stream);
        superroc::hip::LaunchResidualAdd(h, x, attn_out, H, stream);
        superroc::hip::LaunchRMSNorm(attn_out, l.ffn_norm, m, H, eps, stream);
      }
    }
    Emit(b, "attn_post_norm", h, H);
    Emit(b, "attn_out", attn_out, H);
    Emit(b, "ffn_norm_1", m, H);
    if (routed) {
      Emit(b, "ffn_norm_2", moe_in, H);
    }
    RecStage(il, kStOProj, true);

    // Dense GELU branch.
    RecStage(il, kStDense, false);
    if (PlainDense(l)) {
      if (!PlainFeedForward(l, m, 1, dense, /*prompt=*/false, error)) {
        return false;
      }
    } else if (!Check(
                   Gemma4DenseGeluDecode(
                       KernelType(l.gate.type), l.gate.p, l.up.p, l.down.p, m,
                       static_cast<std::uint32_t>(H),
                       static_cast<std::uint32_t>(config.feed_forward_length),
                       dense, stream),
                   "Gemma4DenseGeluDecode", error)) {
      return false;
    }
    if (routed) {
      superroc::hip::LaunchRMSNorm(dense, l.post_ffw_norm_1, m, H, eps, stream);
      Emit(b, "ffn_mlp", m, H);
    } else {
      // Dense: the branch output is normed with post_ffw_norm directly.
      superroc::hip::LaunchRMSNorm(dense, l.post_ffw_norm, f, H, eps, stream);
    }
    RecStage(il, kStDense, true);

    const float* out_scale =
        options.inject == EngineInject::kLayerOutputScaleMissing
            ? InjectOnes()
            : l.layer_output_scale;
    if (routed) {
      // Router and routed experts.
      RecStage(il, kStRouter, false);
      const std::size_t E = config.expert_count;
      const std::size_t K = config.expert_used_count;
      Gemv(l.gate_inp, router_in, router_logits);
      Emit(b, "ffn_moe_logits", router_logits, E);
      if (!Check(Gemma4RouteRows(router_logits, ExpertScale(il), 1,
                                 static_cast<std::uint32_t>(E),
                                 static_cast<std::uint32_t>(K), route_ids,
                                 route_w, stream),
                 "Gemma4RouteRows", error)) {
        return false;
      }
      Emit(b, "ffn_moe_weights_norm", route_w, K);
      EmitIds(b, route_ids, K);
      RecStage(il, kStRouter, true);
      // Gate calibration: a fault between routing and the experts (the routed
      // weights are traced unswapped, the experts consume them swapped).
      if (options.inject == EngineInject::kExpertWeightSwap && K >= 2) {
        if (hipStreamSynchronize(stream) != hipSuccess) {
          if (error != nullptr) {
            *error = HipError("expert weight swap");
          }
          return false;
        }
        float top[2] = {0.0F, 0.0F};
        if (hipMemcpy(top, route_w, sizeof(top), hipMemcpyDeviceToHost) !=
                hipSuccess ||
            hipMemcpy(route_w, top + 1, sizeof(float), hipMemcpyHostToDevice) !=
                hipSuccess ||
            hipMemcpy(route_w + 1, top, sizeof(float), hipMemcpyHostToDevice) !=
                hipSuccess) {
          if (error != nullptr) {
            *error = HipError("expert weight swap");
          }
          return false;
        }
      }
      RecStage(il, kStExperts, false);
      if (!Check(
              Gemma4ExpertGeluDecode(
                  KernelType(l.gate_up_exps.type), l.gate_up_exps.p,
                  l.down_exps.p, moe_in, route_ids, route_w,
                  static_cast<std::uint32_t>(K), static_cast<std::uint32_t>(E),
                  static_cast<std::uint32_t>(H),
                  static_cast<std::uint32_t>(config.expert_feed_forward_length),
                  moe, stream),
              "Gemma4ExpertGeluDecode", error)) {
        return false;
      }
      RecStage(il, kStExperts, true);
      RecStage(il, kStTail, false);
      Emit(b, "ffn_moe_out", moe, H);
      // Feed-forward tail in one launch (bit-identical to the shared norm,
      // residual and add-scale kernels); x is the output and the second norm's
      // scratch, distinct from the traced outputs.
      if (!Check(Gemma4FfnTail(
                     moe, m, attn_out, l.post_ffw_norm_2, l.post_ffw_norm,
                     out_scale, eps, H, tracing ? moe_in : nullptr,
                     tracing ? f : nullptr, tracing ? h : nullptr, x, stream),
                 "Gemma4FfnTail", error)) {
        return false;
      }
    } else {
      // Dense: the block output is the residual plus the scaled normed
      // branch output; the router and expert stage spans stay (empty).
      RecStage(il, kStRouter, false);
      RecStage(il, kStRouter, true);
      RecStage(il, kStExperts, false);
      RecStage(il, kStExperts, true);
      RecStage(il, kStTail, false);
      if (!Check(Gemma4AddScale(f, attn_out, out_scale, H, x, stream),
                 "Gemma4AddScale", error)) {
        return false;
      }
    }
    RecStage(il, kStTail, true);
    if (routed) {
      Emit(b, "ffn_moe", moe_in, H);
      Emit(b, "ffn_moe_combined", f, H);
    }
    Emit(b, "ffn_post_norm", routed ? h : f, H);
    Emit(b, "l_out", x, H);
    if (!tap_layers.empty()) {
      const std::size_t tap = TapIndex(il);
      if (tap < tap_layers.size()) {
        CaptureTaps(x, tap, 1, tap_verify);
        if (il == tap_layers.back()) {
          tap_verify_rows = 1;
        }
      }
    }
    if (trace_failed) {
      trace_failed = false;
      if (error != nullptr) {
        *error = "a traced copy failed";
      }
      return false;
    }
    if (hipGetLastError() != hipSuccess) {
      if (error != nullptr) {
        *error = HipError("block launch");
      }
      return false;
    }
    return true;
  }

  bool EnsureVerifyScratch(std::string* error) {
    if (vx != nullptr) {
      return true;
    }
    const std::size_t H = config.hidden_size;
    std::size_t qw = 0;
    for (std::uint32_t il = 0; il < config.block_count; ++il) {
      qw = std::max(
          qw, static_cast<std::size_t>(config.num_heads) * config.HeadDim(il));
    }
    const std::size_t n = kStepRows;
    std::size_t unused = 0;
    const auto rows = [&](std::size_t w) {
      return Alloc<float>(n * w, &unused);
    };
    vx = rows(H);
    vh = rows(kVerifyRows / kStepRows * H);  // a long check's head reads it
    vq = rows(qw);
    vk = rows(qw);
    vv = rows(qw);
    vattn = rows(qw);
    vo = rows(H);
    vattn_out = rows(H);
    vm = rows(H);
    vdense = rows(H);
    vrouter_in = rows(H);
    vrouter_logits = rows(std::max<std::size_t>(config.expert_count, 1));
    vroute_w = rows(std::max<std::size_t>(config.expert_used_count, 1));
    vmoe_in = rows(H);
    vmoe = rows(H);
    vlogits = rows(kVerifyRows / kStepRows *
                   static_cast<std::size_t>(config.vocab_size));
    vroute_ids = Alloc<std::int32_t>(
        n * std::max<std::size_t>(config.expert_used_count, 1), &unused);
    if ((H % 32) == 0) {
      vqkv_q = Alloc<std::int8_t>(n * H, &unused);
      vqkv_d = Alloc<float>(n * (H / 32), &unused);
    }
    for (void* ptr :
         {static_cast<void*>(vx), static_cast<void*>(vh),
          static_cast<void*>(vq), static_cast<void*>(vk),
          static_cast<void*>(vv), static_cast<void*>(vattn),
          static_cast<void*>(vo), static_cast<void*>(vattn_out),
          static_cast<void*>(vm), static_cast<void*>(vdense),
          static_cast<void*>(vrouter_in), static_cast<void*>(vrouter_logits),
          static_cast<void*>(vroute_w), static_cast<void*>(vmoe_in),
          static_cast<void*>(vmoe), static_cast<void*>(vlogits),
          static_cast<void*>(vroute_ids)}) {
      if (ptr == nullptr) {
        if (error != nullptr) {
          *error = "verify scratch allocation failed";
        }
        return false;
      }
    }
    return true;
  }

  // y [n][t.rows] = xin [n][t.cols] through t, each row bit-identical to
  // Gemv of that row: the FP4 verify GEMV or the Q8_0 product of several
  // rows, which read the matrix once, else one Gemv per row (exactly the
  // single step's launches).
  void GemvVerifyRows(const DevTensor& t, const float* xin, std::uint32_t n,
                      float* y) {
    if (n >= 2 && superroc::hip::IsRocmFp4(t.type) &&
        superroc::hip::RocmFp4ShapeOk(static_cast<std::size_t>(t.rows),
                                      static_cast<std::size_t>(t.cols)) &&
        superroc_fp4_gemv_verify_m(
            superroc::hip::RocmFp4Qtype(t.type), t.p, xin, y,
            static_cast<int>(t.cols), static_cast<int>(t.rows),
            static_cast<int>(n), stream) == SUPERROC_FP4_OK) {
      return;
    }
    if (superroc::hip::IsDenseFp5(t.type)) {
      superroc::hip::DenseFp5Rows(t.p, xin, y, n, t.rows, t.cols, stream,
                                  "gemma4 projection");
      return;
    }
    if (n >= 2 && (t.type == GgmlType::kQ8_0 || PlainQuant(t.type))) {
      superroc::hip::LaunchBatchedQuantGEMMFp32(
          t.type, t.p, xin, y, n, static_cast<std::size_t>(t.rows),
          static_cast<std::size_t>(t.cols), stream);
      return;
    }
    for (std::uint32_t r = 0; r < n; ++r) {
      Gemv(t, xin + static_cast<std::size_t>(r) * t.cols,
           y + static_cast<std::size_t>(r) * t.rows);
    }
  }

  // Q, K and (sliding) V of n rows from one quantisation of xin: the first
  // matrix quantises, the rest reuse that copy. Any refusal reruns every
  // matrix through GemvVerifyRows.
  void GemvVerifyQkv(const float* xin, const DevLayer& l, std::uint32_t n,
                     float* yq, float* yk, float* yv) {
    const DevTensor& a = l.q;
    const DevTensor& b = l.k;
    const bool grouped =
        n >= 2 && superroc::hip::IsRocmFp4(a.type) && b.type == a.type &&
        b.cols == a.cols &&
        (l.full || (l.v.type == a.type && l.v.cols == a.cols)) &&
        superroc::hip::RocmFp4ShapeOk(static_cast<std::size_t>(a.rows),
                                      static_cast<std::size_t>(a.cols)) &&
        superroc::hip::RocmFp4ShapeOk(static_cast<std::size_t>(b.rows),
                                      static_cast<std::size_t>(b.cols)) &&
        (l.full ||
         superroc::hip::RocmFp4ShapeOk(static_cast<std::size_t>(l.v.rows),
                                       static_cast<std::size_t>(l.v.cols)));
    if (grouped) {
      const int qt = superroc::hip::RocmFp4Qtype(a.type);
      const int k = static_cast<int>(a.cols);
      const int m = static_cast<int>(n);
      const std::size_t rb = superroc_fp4_row_bytes(qt, k);
      // More rows go through the matrix unit one matrix at a time.
      constexpr int kMostInOneLaunch = 8;
      if (m <= kMostInOneLaunch && vqkv_q != nullptr && vqkv_d != nullptr &&
          rb != 0) {
        Gemma4QkvDesc desc[3];
        desc[0] = {a.p, rb, static_cast<int>(a.rows), yq};
        desc[1] = {b.p, rb, static_cast<int>(b.rows), yk};
        int count = 2;
        if (!l.full) {
          desc[2] = {l.v.p, rb, static_cast<int>(l.v.rows), yv};
          count = 3;
        }
        if (Gemma4QkvVerifyGroup(qt, desc, count, xin, vqkv_q, vqkv_d, k, m,
                                 stream) == Gemma4Status::kOk) {
          return;
        }
      }
      bool ok = superroc_fp4_gemv_verify_m(qt, a.p, xin, yq, k,
                                           static_cast<int>(a.rows), m,
                                           stream) == SUPERROC_FP4_OK &&
                superroc_fp4_gemv_verify_m_xq(qt, b.p, xin, yk, k,
                                              static_cast<int>(b.rows), m,
                                              stream) == SUPERROC_FP4_OK;
      if (ok && !l.full) {
        ok = superroc_fp4_gemv_verify_m_xq(qt, l.v.p, xin, yv, k,
                                           static_cast<int>(l.v.rows), m,
                                           stream) == SUPERROC_FP4_OK;
      }
      if (ok) {
        return;
      }
    }
    GemvVerifyRows(l.q, xin, n, yq);
    GemvVerifyRows(l.k, xin, n, yk);
    if (!l.full) {
      GemvVerifyRows(l.v, xin, n, yv);
    }
  }

  bool DenseVerifyRows(const DevLayer& l, std::uint32_t n, std::string* error) {
    if (PlainDense(l)) {
      return PlainFeedForward(l, vm, n, vdense, /*prompt=*/false, error);
    }
    const std::size_t H = config.hidden_size;
    const Gemma4Status st = Gemma4DenseGeluVerifyFast(
        KernelType(l.gate.type), l.gate.p, l.up.p, l.down.p, vm, n,
        static_cast<std::uint32_t>(H),
        static_cast<std::uint32_t>(config.feed_forward_length), vdense, stream);
    if (st == Gemma4Status::kOk) {
      return true;
    }
    if (st != Gemma4Status::kBadArgument) {
      return Check(st, "Gemma4DenseGeluVerifyFast", error);
    }
    for (std::uint32_t r = 0; r < n; ++r) {
      if (!Check(Gemma4DenseGeluDecode(
                     KernelType(l.gate.type), l.gate.p, l.up.p, l.down.p,
                     vm + static_cast<std::size_t>(r) * H,
                     static_cast<std::uint32_t>(H),
                     static_cast<std::uint32_t>(config.feed_forward_length),
                     vdense + static_cast<std::size_t>(r) * H, stream),
                 "Gemma4DenseGeluDecode", error)) {
        return false;
      }
    }
    return true;
  }

  bool ExpertsVerifyRows(const DevLayer& l, std::uint32_t n,
                         std::string* error) {
    const std::size_t H = config.hidden_size;
    const std::size_t K = config.expert_used_count;
    const Gemma4Status st = Gemma4ExpertGeluVerify(
        KernelType(l.gate_up_exps.type), l.gate_up_exps.p, l.down_exps.p,
        vmoe_in, vroute_ids, vroute_w, n, static_cast<std::uint32_t>(K),
        static_cast<std::uint32_t>(config.expert_count),
        static_cast<std::uint32_t>(H),
        static_cast<std::uint32_t>(config.expert_feed_forward_length), vmoe,
        stream);
    if (st == Gemma4Status::kOk) {
      return true;
    }
    if (st != Gemma4Status::kBadArgument) {
      return Check(st, "Gemma4ExpertGeluVerify", error);
    }
    for (std::uint32_t r = 0; r < n; ++r) {
      if (!Check(
              Gemma4ExpertGeluDecode(
                  KernelType(l.gate_up_exps.type), l.gate_up_exps.p,
                  l.down_exps.p, vmoe_in + static_cast<std::size_t>(r) * H,
                  vroute_ids + static_cast<std::size_t>(r) * K,
                  vroute_w + static_cast<std::size_t>(r) * K,
                  static_cast<std::uint32_t>(K),
                  static_cast<std::uint32_t>(config.expert_count),
                  static_cast<std::uint32_t>(H),
                  static_cast<std::uint32_t>(config.expert_feed_forward_length),
                  vmoe + static_cast<std::size_t>(r) * H, stream),
              "Gemma4ExpertGeluDecode", error)) {
        return false;
      }
    }
    return true;
  }

  // One block over n verify rows at positions pos0 .. pos0+n-1: Block's
  // arithmetic per row, with each weight read once for the rows. Only the
  // untraced, uninjected path (Verify falls back otherwise).
  bool BlockVerify(std::uint32_t il, std::uint32_t pos0, std::uint32_t n,
                   std::string* error) {
    const DevLayer& l = layers[il];
    const std::size_t H = config.hidden_size;
    const std::size_t nq = config.num_heads;
    const std::size_t d = l.head_dim;
    const float eps = config.rms_eps;

    superroc::hip::LaunchBatchedRMSNorm(vx, l.attn_norm, vh, nullptr, n, H, eps,
                                        stream);
    VRecBlock(il, 0);
    GemvVerifyQkv(vh, l, n, vq, vk, vv);
    VRecBlock(il, 1);
    // Cache write for every row, then one attention pass in which each K/V
    // row is read once for all n rows. A row's keys stop at its own position,
    // and no row's write lands on a ring row another row still needs, so the
    // writes can all happen first; each row's bits equal its single step.
    if (l.full) {
      const Gemma4RopeParams rope = FullRope(il);
      if (!Check(Gemma4QkNormRopeWriteFull(vq, vk, l.q_norm, eps, rope, pos0, n,
                                           static_cast<std::uint32_t>(nq),
                                           planes[il], stream),
                 "Gemma4QkNormRopeWriteFull", error) ||
          !Check(Gemma4AttnFullVerify(vq, planes[il], l.k_norm, rope, pos0, n,
                                      static_cast<std::uint32_t>(nq), vattn,
                                      attn_scratch, attn_scratch_bytes, stream),
                 "Gemma4AttnFullVerify", error)) {
        return false;
      }
    } else {
      const Gemma4RopeParams rope{config.rope_freq_base_swa, nullptr,
                                  static_cast<std::uint32_t>(d)};
      if (!Check(Gemma4QkNormRopeWriteSliding(
                     vq, vk, vv, l.q_norm, l.k_norm, eps, rope, pos0, n,
                     static_cast<std::uint32_t>(nq), rings[il], stream),
                 "Gemma4QkNormRopeWriteSliding", error) ||
          !Check(
              Gemma4AttnSlidingVerify(vq, SlidingRing(il), pos0, n,
                                      static_cast<std::uint32_t>(nq), vattn,
                                      attn_scratch, attn_scratch_bytes, stream),
              "Gemma4AttnSlidingVerify", error)) {
        return false;
      }
    }
    VRecBlock(il, 2);
    GemvVerifyRows(l.o, vattn, n, vo);
    VRecBlock(il, 3);
    const bool routed = config.expert_count != 0;
    if (routed) {
      if (!Check(Gemma4AttnTailRows(vo, vx, l.post_attention_norm, l.ffn_norm,
                                    l.gate_inp_scale,
                                    1.0F / std::sqrt(static_cast<float>(H)),
                                    l.pre_ffw_norm_2, eps, H, n, nullptr,
                                    vattn_out, vm, vrouter_in, vmoe_in, stream),
                 "Gemma4AttnTailRows", error)) {
        return false;
      }
    } else {
      // Dense: the unfused attention tail (no router or expert inputs).
      superroc::hip::LaunchBatchedRMSNorm(vo, l.post_attention_norm, vh,
                                          nullptr, n, H, eps, stream);
      superroc::hip::LaunchBatchedResidualAdd(vh, vx, vattn_out, n, H, stream);
      superroc::hip::LaunchBatchedRMSNorm(vattn_out, l.ffn_norm, vm, nullptr, n,
                                          H, eps, stream);
    }
    VRecBlock(il, 4);
    if (!DenseVerifyRows(l, n, error)) {
      return false;
    }
    VRecBlock(il, 5);
    if (routed) {
      superroc::hip::LaunchBatchedRMSNorm(vdense, l.post_ffw_norm_1, vm,
                                          nullptr, n, H, eps, stream);
      const std::size_t E = config.expert_count;
      const std::size_t K = config.expert_used_count;
      VRecBlock(il, 6);
      if (l.gate_inp.type == GgmlType::kF32) {
        if (!Check(
                Gemma4RouterVerifyRows(
                    static_cast<const float*>(l.gate_inp.p), vrouter_in,
                    static_cast<std::uint32_t>(H),
                    static_cast<std::uint32_t>(E), n, vrouter_logits, stream),
                "Gemma4RouterVerifyRows", error)) {
          return false;
        }
      } else {
        for (std::uint32_t r = 0; r < n; ++r) {
          Gemv(l.gate_inp, vrouter_in + static_cast<std::size_t>(r) * H,
               vrouter_logits + static_cast<std::size_t>(r) * E);
        }
      }
      VRecBlock(il, 7);
      if (!Check(Gemma4RouteRows(vrouter_logits, l.down_exps_scale, n,
                                 static_cast<std::uint32_t>(E),
                                 static_cast<std::uint32_t>(K), vroute_ids,
                                 vroute_w, stream),
                 "Gemma4RouteRows", error)) {
        return false;
      }
      if (vstats_active &&
          hipMemcpyAsync(
              vids_host.data() + static_cast<std::size_t>(il) * kVerifyRows * K,
              vroute_ids,
              static_cast<std::size_t>(n) * K * sizeof(std::int32_t),
              hipMemcpyDeviceToHost, stream) != hipSuccess) {
        vstats_ids_ok = false;
      }
      VRecBlock(il, 8);
      if (!ExpertsVerifyRows(l, n, error)) {
        return false;
      }
      VRecBlock(il, 9);
      if (!Check(Gemma4FfnTailRows(vmoe, vm, vattn_out, l.post_ffw_norm_2,
                                   l.post_ffw_norm, l.layer_output_scale, eps,
                                   H, n, nullptr, nullptr, nullptr, vx, stream),
                 "Gemma4FfnTailRows", error)) {
        return false;
      }
    } else {
      // Dense: post_ffw_norm on the branch output, then residual + scale.
      VRecBlock(il, 6);
      VRecBlock(il, 7);
      VRecBlock(il, 8);
      superroc::hip::LaunchBatchedRMSNorm(vdense, l.post_ffw_norm, vmoe,
                                          nullptr, n, H, eps, stream);
      VRecBlock(il, 9);
      if (!Check(Gemma4AddScale(vmoe, vattn_out, l.layer_output_scale, n * H,
                                vx, stream),
                 "Gemma4AddScale", error)) {
        return false;
      }
    }
    if (hipGetLastError() != hipSuccess) {
      if (error != nullptr) {
        *error = HipError("verify block launch");
      }
      return false;
    }
    return true;
  }
};

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::~Engine() = default;

std::string Engine::PromptRouteReport() const {
  const Impl& e = *impl_;
  const bool experts = e.config.expert_count != 0;
  const char* route = e.pxh == nullptr            ? "off"
                      : experts && !e.experts_f16 ? "without-experts"
                                                  : "on";
  std::size_t bytes = e.pxh == nullptr ? 0
                                       : static_cast<std::size_t>(e.pf_rows) *
                                             e.pxh_cols * sizeof(__half);
  if (e.experts_f16) {
    bytes += ::QwenMoeRoutedF16ScratchHeldBytes();
  }
  return std::string("half_precision=") + route +
         " scratch_bytes=" + std::to_string(bytes) +
         (G4F16PromptMode() >= 1 &&
                  (e.pxh == nullptr ||
                   (experts && G4F16PromptMode() >= 3 && !e.experts_f16))
              ? " detail=not enough device memory for the rest"
              : "");
}

const Config& Engine::config() const noexcept {
  return impl_->config;
}
std::size_t Engine::WeightBytes() const noexcept {
  return impl_->weight_bytes;
}
std::size_t Engine::StateBytes() const noexcept {
  return impl_->state_bytes;
}

// Mirrors the session-state sizing in Load: the full-block planes for
// `max_context` rows, the sliding rings, the attention scratch and the
// prompt scratch, plus the fixed vectors.
std::size_t Engine::StateBytesForContext(const Config& config,
                                         std::uint32_t max_context) {
  std::size_t bytes = 0;
  for (std::uint32_t i = 0; i < config.block_count; ++i) {
    const std::size_t row =
        static_cast<std::size_t>(config.HeadCountKv(i)) * config.HeadDim(i);
    if (config.IsFull(i)) {
      bytes +=
          static_cast<std::size_t>(max_context) * row * sizeof(std::uint16_t);
    } else {
      bytes +=
          2 * static_cast<std::size_t>(kRingRows) * row * sizeof(std::uint16_t);
    }
  }
  // The full-block prompt scratch of the first full block, as Load sizes it.
  // Load reads the rotating-pair count from the device; both model sizes
  // have 64 (the fast prefill form takes four rotating steps).
  for (std::uint32_t i = 0; i < config.block_count; ++i) {
    if (!config.IsFull(i))
      continue;
    bytes +=
        Gemma4AttnFullPrefillScratchBytes(max_context, config.HeadCountKv(i),
                                          /*rot_pairs=*/64);
    break;
  }
  const std::size_t hidden = config.hidden_size;
  const std::size_t qw = static_cast<std::size_t>(config.num_heads) * 512;
  bytes += 9 * hidden * sizeof(float) + 4 * qw * sizeof(float) +
           static_cast<std::size_t>(config.expert_count) * sizeof(float) +
           static_cast<std::size_t>(config.expert_used_count) *
               (sizeof(float) + sizeof(std::int32_t)) +
           static_cast<std::size_t>(config.vocab_size) * sizeof(float);
  bytes += std::max(
      Gemma4AttnDecodeScratchBytes(max_context, config.num_heads),
      Gemma4AttnVerifyScratchBytes(max_context, config.num_heads, kStepRows));
  return bytes;
}
hipStream_t Engine::Stream() const noexcept {
  return impl_->stream;
}
void Engine::Reset() noexcept {
  impl_->live_prefix.reset();
  impl_->position = 0;
  impl_->chunk_rows = 0;
  impl_->verify_rows_done = 0;
  impl_->tap_prompt_rows = 0;
  impl_->tap_verify_rows = 0;
}
std::uint32_t Engine::Position() const noexcept {
  return impl_->position;
}
void Engine::SetCancellationCheck(std::function<bool()> check) {
  impl_->pacer.SetCheck(std::move(check));
}
void Engine::SetTrace(EngineTrace trace) {
  impl_->trace = std::move(trace);
}

bool Engine::Rollback(std::uint32_t r) noexcept {
  if (r > impl_->position || r > 2048) {
    return false;
  }
  impl_->position -= r;
  if (auto p = impl_->live_prefix.lock(); p && impl_->position < p->count)
    impl_->live_prefix.reset();
  impl_->chunk_rows = 0;
  return true;
}

namespace {

constexpr std::uint32_t kSnapshotMagic = 0x53533447U;  // "G4SS"
constexpr std::uint32_t kLayoutL3 = 3;

/// CONTRACT section 3: six u32 words {magic, layout, P, ring_rows, window,
/// block_count}, then one pattern byte per block (1 = sliding, 0 = full),
/// then the KV heads per block (u32), then the head dim per block (u32);
/// then every sliding block (block order) K rows then V rows, then every
/// full block's V-hat rows.
struct SnapshotHeader {
  std::uint32_t magic;
  std::uint32_t layout;
  std::uint32_t position;
  std::uint32_t ring_rows;
  std::uint32_t window;
  std::uint32_t block_count;
};

std::size_t SnapshotHeaderBytes(const Config& c) {
  return sizeof(SnapshotHeader) +
         (1 + 2 * sizeof(std::uint32_t)) * c.block_count;
}

/// The first position a sliding block's snapshot rows carry: the window
/// start P - window + 1 floored to 16, so the rows cover the 16-aligned
/// key tiles a later prefill reads from the restored ring (every row the
/// first tile loads must hold the same bytes in the cold and the restored
/// run). Layout 3 carries these rows; layout 2 started at the exact
/// window start.
std::uint32_t SnapshotFirst(const Config& c, std::uint32_t P) {
  const std::uint32_t raw =
      P + 1 > c.sliding_window ? P + 1 - c.sliding_window : 0;
  return raw & ~std::uint32_t{15};
}

std::size_t SnapshotBytes(const Config& c, std::uint32_t P) {
  const std::uint32_t first = SnapshotFirst(c, P);
  std::size_t bytes = SnapshotHeaderBytes(c);
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    const std::size_t row = 2ULL * c.HeadCountKv(b) * c.HeadDim(b);
    bytes += c.IsFull(b) ? row * P : 2 * row * (P - first);
  }
  return bytes;
}

/// Copies `count` consecutive positions starting at `first` between a ring
/// (rows `ring_rows`, `row_bytes` each) and a host buffer, in position order;
/// the ring range wraps at most once.
bool RingCopy(std::uint8_t* ring, std::uint8_t* host, std::uint32_t first,
              std::uint32_t count, std::uint32_t ring_rows,
              std::size_t row_bytes, bool to_host) {
  std::uint32_t done = 0;
  while (done < count) {
    const std::uint32_t row = (first + done) % ring_rows;
    const std::uint32_t run = std::min(count - done, ring_rows - row);
    std::uint8_t* dev = ring + static_cast<std::size_t>(row) * row_bytes;
    std::uint8_t* h = host + static_cast<std::size_t>(done) * row_bytes;
    const std::size_t bytes = static_cast<std::size_t>(run) * row_bytes;
    const hipError_t rc = to_host
                              ? hipMemcpy(h, dev, bytes, hipMemcpyDeviceToHost)
                              : hipMemcpy(dev, h, bytes, hipMemcpyHostToDevice);
    if (rc != hipSuccess) {
      return false;
    }
    done += run;
  }
  return true;
}

/// Same runs as RingCopy, device to device, queued on `stream`.
bool RingCopyAsync(std::uint8_t* ring, std::uint8_t* packed,
                   std::uint32_t first, std::uint32_t count,
                   std::uint32_t ring_rows, std::size_t row_bytes,
                   bool to_packed, hipStream_t stream) {
  std::uint32_t done = 0;
  while (done < count) {
    const std::uint32_t row = (first + done) % ring_rows;
    const std::uint32_t run = std::min(count - done, ring_rows - row);
    std::uint8_t* dev = ring + static_cast<std::size_t>(row) * row_bytes;
    std::uint8_t* buf = packed + static_cast<std::size_t>(done) * row_bytes;
    const std::size_t bytes = static_cast<std::size_t>(run) * row_bytes;
    const hipError_t rc =
        to_packed
            ? hipMemcpyAsync(buf, dev, bytes, hipMemcpyDeviceToDevice, stream)
            : hipMemcpyAsync(dev, buf, bytes, hipMemcpyDeviceToDevice, stream);
    if (rc != hipSuccess) {
      return false;
    }
    done += run;
  }
  return true;
}

void ReleaseStateCopy(StateCopy& copy) noexcept {
  if (copy.rows != nullptr) {
    if (copy.device >= 0) {
      (void)hipSetDevice(copy.device);
    }
    (void)superroc::core::hip::StateMemory::Shared().Give(copy.rows);
    copy.rows = nullptr;
  }
  copy.prefix.reset();
  copy.row_bytes = 0;
  copy.device = -1;
  copy.head.clear();
}

}  // namespace

StateCopy::~StateCopy() {
  if (rows != nullptr) {
    if (device >= 0) {
      (void)hipSetDevice(device);
    }
    (void)superroc::core::hip::StateMemory::Shared().Give(rows);
    rows = nullptr;
  }
}

StateCopy::StateCopy(StateCopy&& other) noexcept
    : head(std::move(other.head)),
      prefix(std::move(other.prefix)),
      rows(other.rows),
      row_bytes(other.row_bytes),
      device(other.device) {
  other.rows = nullptr;
  other.row_bytes = 0;
  other.device = -1;
}

StateCopy& StateCopy::operator=(StateCopy&& other) noexcept {
  if (this != &other) {
    if (rows != nullptr) {
      if (device >= 0) {
        (void)hipSetDevice(device);
      }
      (void)superroc::core::hip::StateMemory::Shared().Give(rows);
    }
    head = std::move(other.head);
    prefix = std::move(other.prefix);
    rows = other.rows;
    row_bytes = other.row_bytes;
    device = other.device;
    other.rows = nullptr;
    other.row_bytes = 0;
    other.device = -1;
  }
  return *this;
}

std::size_t StateCopy::SharedBytes() const noexcept {
  return prefix != nullptr ? prefix->Bytes() : 0;
}

bool StateCopy::CopyTo(std::span<std::uint8_t> out, std::string* error) const {
  auto fail = [&](const char* why) {
    if (error != nullptr) {
      *error = why;
    }
    return false;
  };
  if (out.size() != size()) {
    return fail("snapshot size does not match its header");
  }
  if (device >= 0 && hipSetDevice(device) != hipSuccess) {
    if (error != nullptr) {
      *error = HipError("snapshot");
    }
    return false;
  }
  if (!head.empty()) {
    std::memcpy(out.data(), head.data(), head.size());
  }
  if (prefix) {
    SnapshotHeader hdr{};
    if (head.size() < sizeof(hdr) || !rows || !prefix->data)
      return fail("missing snapshot rows");
    std::memcpy(&hdr, head.data(), sizeof(hdr));
    if (hdr.position < prefix->count ||
        hdr.position > row_bytes / prefix->stride)
      return fail("invalid shared snapshot length");
    auto* dst = out.data() + head.size();
    auto* src = static_cast<const std::uint8_t*>(rows);
    auto* base = static_cast<const std::uint8_t*>(prefix->data);
    auto emit = [&](const std::uint8_t*& from, std::size_t bytes) {
      if (bytes &&
          hipMemcpy(dst, from, bytes, hipMemcpyDeviceToHost) != hipSuccess)
        return false;
      from += bytes;
      dst += bytes;
      return true;
    };
    if (!emit(src, row_bytes - hdr.position * prefix->stride))
      return fail("snapshot rings");
    for (const auto row : prefix->widths) {
      if (!emit(base, prefix->count * row) ||
          !emit(src, (hdr.position - prefix->count) * row))
        return fail("snapshot plane");
    }
    return true;
  }
  if (row_bytes != 0) {
    if (rows == nullptr || hipMemcpy(out.data() + head.size(), rows, row_bytes,
                                     hipMemcpyDeviceToHost) != hipSuccess) {
      if (error != nullptr) {
        *error = HipError("snapshot");
      }
      return false;
    }
  }
  return true;
}

bool StateCopy::FromBytes(std::span<const std::uint8_t> in,
                          std::size_t head_bytes, StateCopy* out,
                          std::string* error) {
  auto fail = [&](const char* why) {
    if (error != nullptr) {
      *error = why;
    }
    return false;
  };
  if (out == nullptr) {
    return fail("snapshot too short");
  }
  ReleaseStateCopy(*out);
  if (in.size() < head_bytes) {
    return fail("snapshot too short");
  }
  out->head.assign(in.begin(),
                   in.begin() + static_cast<std::ptrdiff_t>(head_bytes));
  out->row_bytes = in.size() - head_bytes;
  if (hipGetDevice(&out->device) != hipSuccess) {
    ReleaseStateCopy(*out);
    if (error != nullptr) {
      *error = HipError("snapshot");
    }
    return false;
  }
  if (out->row_bytes == 0) {
    return true;
  }
  if (superroc::core::hip::StateMemory::Shared().Take(
          &out->rows, out->row_bytes) != hipSuccess) {
    out->rows = nullptr;
    ReleaseStateCopy(*out);
    if (error != nullptr) {
      *error = HipError("snapshot");
    }
    return false;
  }
  if (hipMemcpy(out->rows, in.data() + head_bytes, out->row_bytes,
                hipMemcpyHostToDevice) != hipSuccess) {
    ReleaseStateCopy(*out);
    if (error != nullptr) {
      *error = HipError("snapshot");
    }
    return false;
  }
  return true;
}

bool Engine::SaveSnapshot(std::vector<std::uint8_t>& out,
                          std::string* error_msg) const {
  StateCopy copy;
  if (!SaveSnapshot(copy, error_msg)) {
    return false;
  }
  out.resize(copy.size());
  return copy.CopyTo(out, error_msg);
}

bool Engine::SaveSnapshot(StateCopy& out, std::string* error_msg) const {
  return impl_->SaveState(impl_->position, out, error_msg);
}

std::uint32_t Engine::PassRows() const noexcept {
  return PromptPassRows(impl_->config);
}

bool Engine::PromptChunkHolds(std::uint32_t begin, std::uint32_t end,
                              std::uint32_t p) const noexcept {
  return p > begin && p <= end &&
         end - SnapshotFirst(impl_->config, p) <= kRingRows;
}

bool Engine::SaveSnapshotBehind(std::uint32_t p, std::vector<std::uint8_t>& out,
                                std::span<float> logits,
                                std::string* error_msg) {
  StateCopy copy;
  if (!SaveSnapshotBehind(p, copy, logits, error_msg)) {
    return false;
  }
  out.resize(copy.size());
  return copy.CopyTo(out, error_msg);
}

bool Engine::SaveSnapshotBehind(std::uint32_t p, StateCopy& out,
                                std::span<float> logits,
                                std::string* error_msg) {
  Impl& e = *impl_;
  const Config& c = e.config;
  if (e.chunk_rows == 0 || logits.size() != c.vocab_size ||
      !PromptChunkHolds(e.chunk_begin, e.chunk_begin + e.chunk_rows, p)) {
    if (error_msg != nullptr) {
      *error_msg = "no prompt chunk holds the snapshot's position";
    }
    return false;
  }
  // The head of the row before p, as Prefill runs it on the last one.
  const std::size_t H = c.hidden_size;
  superroc::hip::LaunchRMSNorm(
      e.px + static_cast<std::size_t>(p - 1 - e.chunk_begin) * H, e.output_norm,
      e.h, H, c.rms_eps, e.stream);
  e.Gemv(e.embd, e.h, e.logits);
  if (!e.Check(Gemma4Softcap(e.logits, c.vocab_size, c.final_logit_softcapping,
                             e.stream),
               "Gemma4Softcap", error_msg)) {
    return false;
  }
  if (hipMemcpyAsync(logits.data(), e.logits, logits.size_bytes(),
                     hipMemcpyDeviceToHost, e.stream) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("logits copy");
    }
    return false;
  }
  return e.SaveState(p, out, error_msg);
}

bool Engine::PromptRowLogits(std::uint32_t row, std::span<float> logits,
                             std::string* error_msg) {
  Impl& e = *impl_;
  const Config& c = e.config;
  if (row >= e.chunk_rows || logits.size() != c.vocab_size) {
    if (error_msg != nullptr) {
      *error_msg = "no prompt pass holds this row";
    }
    return false;
  }
  const std::size_t H = c.hidden_size;
  superroc::hip::LaunchRMSNorm(e.px + static_cast<std::size_t>(row) * H,
                               e.output_norm, e.h, H, c.rms_eps, e.stream);
  e.Gemv(e.embd, e.h, e.logits);
  if (!e.Check(Gemma4Softcap(e.logits, c.vocab_size, c.final_logit_softcapping,
                             e.stream),
               "Gemma4Softcap", error_msg)) {
    return false;
  }
  if (hipMemcpyAsync(logits.data(), e.logits, logits.size_bytes(),
                     hipMemcpyDeviceToHost, e.stream) != hipSuccess ||
      hipStreamSynchronize(e.stream) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("logits copy");
    }
    return false;
  }
  return true;
}

bool Engine::Impl::SaveState(std::uint32_t P, StateCopy& out,
                             std::string* error_msg) const {
  const Impl& e = *this;
  const Config& c = e.config;
  auto fail = [&](std::string why) {
    ReleaseStateCopy(out);
    if (error_msg != nullptr) {
      *error_msg = std::move(why);
    }
    return false;
  };
  const double timeline_start = core::CacheTimelineNowMs();
  ReleaseStateCopy(out);
  const std::uint32_t first = SnapshotFirst(c, P);
  const std::size_t header_bytes = SnapshotHeaderBytes(c);
  const std::size_t total_bytes = SnapshotBytes(c, P);
  out.head.assign(header_bytes, 0);
  const SnapshotHeader hdr{kSnapshotMagic, kLayoutL3,        P,
                           kRingRows,      c.sliding_window, c.block_count};
  std::uint8_t* hdr_cur = out.head.data();
  std::memcpy(hdr_cur, &hdr, sizeof(hdr));
  hdr_cur += sizeof(hdr);
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    *hdr_cur++ = c.IsSliding(b) ? 1 : 0;
  }
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    const std::uint32_t kv = c.HeadCountKv(b);
    std::memcpy(hdr_cur, &kv, sizeof(kv));
    hdr_cur += sizeof(kv);
  }
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    const std::uint32_t dim = c.HeadDim(b);
    std::memcpy(hdr_cur, &dim, sizeof(dim));
    hdr_cur += sizeof(dim);
  }
  out.row_bytes = total_bytes - header_bytes;
  if (hipGetDevice(&out.device) != hipSuccess) {
    return fail(HipError("snapshot"));
  }
  std::shared_ptr<StateCopy::Prefix> fresh;
  const auto* flag = core::GetEnv("SUPERROC_G4_SHARE_PREFIX");
  const bool share = !(flag && flag[0] == '0' && !flag[1]);
  if (share && P >= 4096 && P <= e.position && c.FullLayerCount() &&
      c.FullLayerCount() < c.block_count) {
    out.prefix = e.live_prefix.lock();
    if (!out.prefix || out.prefix->device != out.device ||
        P < out.prefix->count || P - out.prefix->count >= 8192) {
      out.prefix.reset();
      fresh = std::make_shared<StateCopy::Prefix>();
      fresh->count = P - P % 2048;
      fresh->device = out.device;
      for (std::uint32_t b = 0; b < c.block_count; ++b) {
        if (c.IsFull(b)) {
          fresh->widths.push_back(2ULL * c.HeadCountKv(b) * c.HeadDim(b));
          fresh->stride += fresh->widths.back();
        }
      }
      if (superroc::core::hip::StateMemory::Shared().Take(
              &fresh->data, fresh->Bytes()) == hipSuccess) {
        out.prefix = fresh;
      } else {
        fresh->data = nullptr;
        fresh.reset();
        (void)hipGetLastError();
      }
    }
  }
  if (out.prefix &&
      superroc::core::hip::StateMemory::Shared().Take(
          &out.rows, out.row_bytes - out.prefix->Bytes()) != hipSuccess) {
    out.rows = nullptr;
    out.prefix.reset();
    fresh.reset();
    (void)hipGetLastError();
  }
  const auto kept = out.prefix ? out.prefix->count : 0U;
  auto* base = fresh ? static_cast<std::uint8_t*>(fresh->data) : nullptr;
  if (!out.prefix && out.row_bytes != 0 &&
      superroc::core::hip::StateMemory::Shared().Take(
          &out.rows, out.row_bytes) != hipSuccess) {
    out.rows = nullptr;
    return fail(HipError("snapshot"));
  }
  const double timeline_alloc = core::CacheTimelineNowMs();
  auto* cur = static_cast<std::uint8_t*>(out.rows);
  for (const bool full_pass : {false, true}) {
    for (std::uint32_t b = 0; b < c.block_count; ++b) {
      if (c.IsFull(b) != full_pass) {
        continue;
      }
      const std::size_t row = 2ULL * c.HeadCountKv(b) * c.HeadDim(b);
      if (full_pass) {
        const auto* plane =
            reinterpret_cast<const std::uint8_t*>(e.planes[b].vhat);
        if (fresh) {
          if (hipMemcpyAsync(base, plane, row * kept, hipMemcpyDeviceToDevice,
                             e.stream) != hipSuccess)
            return fail(HipError("snapshot prefix"));
          base += row * kept;
        }
        if (P > kept &&
            hipMemcpyAsync(cur, plane + row * kept, row * (P - kept),
                           hipMemcpyDeviceToDevice, e.stream) != hipSuccess) {
          return fail(HipError("snapshot"));
        }
        cur += row * (P - kept);
        continue;
      }
      const Gemma4RingView& r = e.rings[b];
      for (std::uint16_t* plane : {r.k, r.v}) {
        if (!RingCopyAsync(reinterpret_cast<std::uint8_t*>(plane), cur, first,
                           P - first, r.rows, row, true, e.stream)) {
          return fail(HipError("snapshot"));
        }
        cur += row * (P - first);
      }
    }
  }
  if (hipStreamSynchronize(e.stream) != hipSuccess) {
    return fail(HipError("snapshot sync"));
  }
  if (fresh)
    e.live_prefix = fresh;
  if (kept)
    core::CacheTimeline("event=shared_prefix rows=%u reused=%d", kept, !fresh);
  core::CacheTimeline(
      "event=snapshot_copy valid=%u from=0 bytes=%zu alloc_ms=%.3f "
      "copy_ms=%.3f",
      P, out.size(), timeline_alloc - timeline_start,
      core::CacheTimelineNowMs() - timeline_alloc);
  return true;
}

bool Engine::RestoreSnapshot(const std::vector<std::uint8_t>& in,
                             std::string* error_msg) {
  if (in.size() < sizeof(SnapshotHeader)) {
    if (error_msg != nullptr) {
      *error_msg = "snapshot too short";
    }
    return false;
  }
  StateCopy copy;
  if (!StateCopy::FromBytes(in, SnapshotHeaderBytes(impl_->config), &copy,
                            error_msg)) {
    return false;
  }
  return RestoreSnapshot(copy, error_msg);
}

bool Engine::RestoreSnapshot(const StateCopy& in, std::string* error_msg) {
  Impl& e = *impl_;
  const Config& c = e.config;
  auto fail = [&](const char* why) {
    if (error_msg != nullptr) {
      *error_msg = why;
    }
    return false;
  };
  SnapshotHeader hdr{};
  if (in.head.size() < sizeof(hdr)) {
    return fail("snapshot too short");
  }
  std::memcpy(&hdr, in.head.data(), sizeof(hdr));
  if (hdr.magic == kSnapshotMagic && hdr.layout == 1) {
    return fail(
        "snapshot layout 1 is no longer read: it has no per-block "
        "geometry; save the session again (layout 3)");
  }
  if (hdr.magic == kSnapshotMagic && hdr.layout == 2) {
    return fail(
        "snapshot layout 2 is no longer read: its sliding rows start at "
        "the exact window start, not at the 16-aligned tile a later "
        "prefill reads; save the session again (layout 3)");
  }
  if (hdr.magic != kSnapshotMagic || hdr.layout != kLayoutL3) {
    return fail("snapshot of another layout");
  }
  if (hdr.ring_rows != kRingRows) {
    return fail("snapshot of another model geometry");
  }
  if (hdr.window != c.sliding_window) {
    return fail("snapshot of another model geometry");
  }
  if (hdr.block_count != c.block_count) {
    return fail("snapshot of another model geometry");
  }
  if (hdr.position > e.options.max_context) {
    return fail("snapshot does not fit this session");
  }
  if (kRingRows < c.sliding_window + 2048) {
    return fail("ring too small for the restored session");
  }
  const std::uint32_t P = hdr.position;
  if (in.size() != SnapshotBytes(c, P) ||
      in.head.size() != SnapshotHeaderBytes(c)) {
    return fail("snapshot size does not match its header");
  }
  const std::uint8_t* geom = in.head.data() + sizeof(hdr);
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    if (geom[b] != (c.IsSliding(b) ? 1 : 0)) {
      return fail("snapshot of another model geometry");
    }
  }
  geom += c.block_count;
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    std::uint32_t kv = 0;
    std::memcpy(&kv, geom + b * sizeof(kv), sizeof(kv));
    if (kv != c.HeadCountKv(b)) {
      return fail("snapshot of another model geometry");
    }
  }
  geom += c.block_count * sizeof(std::uint32_t);
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    std::uint32_t dim = 0;
    std::memcpy(&dim, geom + b * sizeof(dim), sizeof(dim));
    if (dim != c.HeadDim(b)) {
      return fail("snapshot of another model geometry");
    }
  }
  const double timeline_start = core::CacheTimelineNowMs();
  const std::uint32_t first = SnapshotFirst(c, P);
  const auto* cur = static_cast<const std::uint8_t*>(in.rows);
  const auto kept = in.prefix ? in.prefix->count : 0U;
  if (!cur && in.row_bytes)
    return fail("missing snapshot data");
  if (in.prefix) {
    std::size_t i = 0;
    if (!in.prefix->data || kept > P || in.prefix->device != in.device ||
        in.prefix->widths.size() != c.FullLayerCount())
      return fail("invalid snapshot prefix");
    for (std::uint32_t b = 0; b < c.block_count; ++b)
      if (c.IsFull(b) &&
          in.prefix->widths[i++] != 2ULL * c.HeadCountKv(b) * c.HeadDim(b))
        return fail("invalid snapshot prefix geometry");
  }
  const bool same =
      kept && e.position >= kept && e.live_prefix.lock() == in.prefix;
  auto* base =
      kept ? static_cast<const std::uint8_t*>(in.prefix->data) : nullptr;
  e.live_prefix.reset();
  e.position = 0;  // an interrupted restore leaves an empty session
  e.chunk_rows = 0;
  e.verify_rows_done = 0;
  // The sliding prefill reads 16-aligned key tiles from t_begin_raw floored
  // to 16, and `first` (the carried range's start) is the window start
  // floored to 16, so the uploads below rewrite every row those tiles load.
  // Rows below `first` are masked for every future query row, so any finite
  // value there is neutral, but uninitialized memory can hold a NaN or Inf
  // and the value sum turns 0 * NaN into NaN. Zero the rings first; the
  // uploads below rewrite the carried range.
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    if (c.IsFull(b)) {
      continue;
    }
    const std::size_t ring_row =
        static_cast<std::size_t>(c.HeadCountKv(b)) * c.HeadDim(b);
    const Gemma4RingView& r = e.rings[b];
    for (std::uint16_t* plane : {r.k, r.v}) {
      if (hipMemsetAsync(plane, 0, r.rows * ring_row * sizeof(std::uint16_t),
                         e.stream) != hipSuccess) {
        return fail("snapshot ring clear failed");
      }
    }
  }
  for (const bool full_pass : {false, true}) {
    for (std::uint32_t b = 0; b < c.block_count; ++b) {
      if (c.IsFull(b) != full_pass) {
        continue;
      }
      const std::size_t row = 2ULL * c.HeadCountKv(b) * c.HeadDim(b);
      if (full_pass) {
        auto* plane = reinterpret_cast<std::uint8_t*>(e.planes[b].vhat);
        if (kept) {
          if (!same &&
              hipMemcpyAsync(plane, base, row * kept, hipMemcpyDeviceToDevice,
                             e.stream) != hipSuccess)
            return fail("snapshot prefix upload failed");
          base += row * kept;
        }
        if (P > kept &&
            (cur == nullptr ||
             hipMemcpyAsync(plane + row * kept, cur, row * (P - kept),
                            hipMemcpyDeviceToDevice, e.stream) != hipSuccess)) {
          return fail("snapshot upload failed");
        }
        cur += row * (P - kept);
        continue;
      }
      const Gemma4RingView& r = e.rings[b];
      for (std::uint16_t* plane : {r.k, r.v}) {
        if (!RingCopyAsync(reinterpret_cast<std::uint8_t*>(plane),
                           const_cast<std::uint8_t*>(cur), first, P - first,
                           r.rows, row, false, e.stream)) {
          return fail("snapshot upload failed");
        }
        cur += row * (P - first);
      }
    }
  }
  if (hipStreamSynchronize(e.stream) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("snapshot sync");
    }
    return false;
  }
  e.live_prefix = in.prefix;
  e.position = P;
  core::CacheTimeline("event=snapshot_restore valid=%u bytes=%zu ms=%.3f", P,
                      in.size(), core::CacheTimelineNowMs() - timeline_start);
  return true;
}

void Engine::PoisonRingForTest() {
  Impl& e = *impl_;
  const Config& c = e.config;
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    if (c.IsFull(b)) {
      continue;
    }
    const std::size_t ring_row =
        static_cast<std::size_t>(c.HeadCountKv(b)) * c.HeadDim(b);
    const Gemma4RingView& r = e.rings[b];
    for (std::uint16_t* plane : {r.k, r.v}) {
      // 0x7e7e is a NaN in half; a byte-wise memset value.
      (void)hipMemset(plane, 0x7e, r.rows * ring_row * sizeof(std::uint16_t));
    }
  }
}

std::unique_ptr<Engine> Engine::Load(const std::string& path,
                                     const EngineOptions& options,
                                     std::string* error_msg) {
  std::string error;
  auto fail = [&](std::string why) -> std::unique_ptr<Engine> {
    if (error_msg != nullptr) {
      *error_msg = std::move(why);
    }
    return nullptr;
  };
  auto impl = std::make_unique<Impl>();
  impl->options = options;
  impl->reader = core::GgufReader::OpenFile(
      path, &error, core::GgufReader::FileRole::kModelStored);
  if (!impl->reader) {
    return fail("open: " + error);
  }
  auto config = Config::FromGguf(*impl->reader, &error);
  if (!config) {
    return fail("config: " + error);
  }
  impl->config = *config;
  auto weights = Weights::Bind(*impl->reader, *config, &error);
  if (!weights) {
    return fail("bind: " + error);
  }
  for (const auto& l : weights->layers) {
    for (const TensorRef* t :
         {&l.attn_q, &l.attn_k, &l.attn_v, &l.attn_output, &l.ffn_gate,
          &l.ffn_up, &l.ffn_down, &l.ffn_gate_up_exps, &l.ffn_down_exps}) {
      if (!t->empty() && t->type != GgmlType::kQ4_0_ROCMFP4 &&
          t->type != GgmlType::kQ4_0_ROCMFP4_FAST &&
          t->type != GgmlType::kQ5_0_ROCMFP5 &&
          t->type != GgmlType::kQ8_0_ROCMFPX && t->type != GgmlType::kQ8_0 &&
          (!PlainQuant(t->type) || t == &l.ffn_gate_up_exps ||
           t == &l.ffn_down_exps)) {
        return fail(std::string(t->name) +
                    ": storage type not served by the GPU path");
      }
    }
  }
  // One storage type per operator group (the kernels take one type), and the
  // embedding / router types the shared kernels serve.
  if ((!PlainQuant(weights->token_embd.type) ||
       superroc::hip::IsDenseFp5(weights->token_embd.type)) &&
      weights->token_embd.type != GgmlType::kQ8_0) {
    return fail("token_embd: storage type not served by the GPU path");
  }
  const bool moe = config->expert_count != 0;
  for (const auto& l : weights->layers) {
    if (moe && (l.ffn_gate_up_exps.type != l.ffn_down_exps.type ||
                l.ffn_gate_inp.type != GgmlType::kF32)) {
      return fail(std::string(l.ffn_gate_up_exps.name) +
                  ": mixed storage types in one operator group");
    }
  }
  if (hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking) !=
      hipSuccess) {
    return fail(HipError("stream"));
  }
  Impl& e = *impl;
  if (!e.Upload(weights->token_embd, &e.embd, &error) ||
      !e.UploadVec(weights->output_norm, &e.output_norm, &error) ||
      !e.UploadVec(weights->rope_freqs, &e.rope_factors, &error)) {
    return fail(error);
  }
  e.layers.resize(config->block_count);
  for (std::uint32_t i = 0; i < config->block_count; ++i) {
    const LayerWeights& w = weights->layers[i];
    DevLayer& d = e.layers[i];
    d.full = config->IsFull(i);
    d.head_dim = config->HeadDim(i);
    d.kv_heads = config->HeadCountKv(i);
    bool ok = e.Upload(w.attn_q, &d.q, &error) &&
              e.Upload(w.attn_k, &d.k, &error) &&
              (d.full || e.Upload(w.attn_v, &d.v, &error)) &&
              e.Upload(w.attn_output, &d.o, &error) &&
              e.Upload(w.ffn_gate, &d.gate, &error) &&
              e.Upload(w.ffn_up, &d.up, &error) &&
              e.Upload(w.ffn_down, &d.down, &error) &&
              (!moe || (e.Upload(w.ffn_gate_inp, &d.gate_inp, &error) &&
                        e.Upload(w.ffn_gate_up_exps, &d.gate_up_exps, &error) &&
                        e.Upload(w.ffn_down_exps, &d.down_exps, &error)));
    ok = ok && e.UploadVec(w.attn_norm, &d.attn_norm, &error) &&
         e.UploadVec(w.attn_q_norm, &d.q_norm, &error) &&
         e.UploadVec(w.attn_k_norm, &d.k_norm, &error) &&
         e.UploadVec(w.post_attention_norm, &d.post_attention_norm, &error) &&
         e.UploadVec(w.ffn_norm, &d.ffn_norm, &error) &&
         e.UploadVec(w.post_ffw_norm, &d.post_ffw_norm, &error) &&
         (!moe ||
          (e.UploadVec(w.pre_ffw_norm_2, &d.pre_ffw_norm_2, &error) &&
           e.UploadVec(w.post_ffw_norm_1, &d.post_ffw_norm_1, &error) &&
           e.UploadVec(w.post_ffw_norm_2, &d.post_ffw_norm_2, &error) &&
           e.UploadVec(w.ffn_gate_inp_scale, &d.gate_inp_scale, &error) &&
           e.UploadVec(w.ffn_down_exps_scale, &d.down_exps_scale, &error))) &&
         e.UploadVec(w.layer_output_scale, &d.layer_output_scale, &error);
    if (!ok) {
      return fail(error);
    }
  }
#if defined(ENGINE_ENABLE_HIP)
  // No gain measured on a real NPU yet, so no user is offered it.
  if (::superroc::npu::UnofferedPathRequested("SUPERROC_GEMMA_NPU")) {
    // The dense gate/up only.
    std::vector<Gemma4NpuLayer> npu_layers;
    npu_layers.reserve(e.layers.size());
    for (const DevLayer& d : e.layers) {
      Gemma4NpuLayer nl;
      nl.gate = d.gate.p;
      nl.up = d.up.p;
      nl.gate_type = d.gate.type;
      nl.up_type = d.up.type;
      npu_layers.push_back(nl);
    }
    std::string why;
    e.npu_ = Gemma4Npu::Create(*config, npu_layers, PromptPassRows(*config),
                               e.stream, &why);
    if (e.npu_ == nullptr && why != "off") {
      std::fprintf(stderr, "superroc: npu prefill off: %s\n", why.c_str());
    }
  }
#endif
  // The weights stay on the device; the mapping is no longer read. The
  // widest reduction of the uploaded projections sizes both warm-ups: the full
  // blocks' output projection or the dense feed-forward's second product.
  std::size_t max_reduction =
      std::max(static_cast<std::size_t>(e.embd.cols),
               static_cast<std::size_t>(config->feed_forward_length));
  for (const DevLayer& d : e.layers) {
    for (const DevTensor* t : {&d.q, &d.k, &d.v, &d.o}) {
      max_reduction =
          std::max(max_reduction, static_cast<std::size_t>(t->cols));
    }
  }
  max_reduction = std::max(max_reduction, kMaxReduction);
  if (!superroc::hip::WarmupRocmFp4Slots(max_reduction, e.stream)) {
    return fail("FP4 GEMV warm-up failed");
  }
  // The multi-row verify GEMV's Q8 buffer for 16 rows at the widest
  // reduction; a short reserve only makes Verify fall back per row.
  (void)superroc_fp4_verify_m_reserve(
      static_cast<int>(Impl::kStepRows * max_reduction));

  // Session state, sized for max_context at creation (fails closed).
  const std::uint32_t ctx = options.max_context;
  if (ctx == 0 || ctx > config->context_length) {
    return fail("max_context out of range");
  }
  e.rings.resize(config->block_count);
  e.planes.resize(config->block_count);
  for (std::uint32_t i = 0; i < config->block_count; ++i) {
    const std::size_t row =
        static_cast<std::size_t>(config->HeadCountKv(i)) * config->HeadDim(i);
    if (config->IsFull(i)) {
      Gemma4FullPlaneView& p = e.planes[i];
      p.vhat = e.Alloc<std::uint16_t>(static_cast<std::size_t>(ctx) * row,
                                      &e.state_bytes);
      p.capacity = ctx;
      p.kv_heads = config->HeadCountKv(i);
      p.head_dim = config->HeadDim(i);
      if (p.vhat == nullptr) {
        return fail("state allocation failed (full plane)");
      }
    } else {
      Gemma4RingView& r = e.rings[i];
      r.k = e.Alloc<std::uint16_t>(kRingRows * row, &e.state_bytes);
      r.v = e.Alloc<std::uint16_t>(kRingRows * row, &e.state_bytes);
      r.rows = kRingRows;
      r.kv_heads = config->HeadCountKv(i);
      r.head_dim = config->HeadDim(i);
      r.window = config->sliding_window;
      if (r.k == nullptr || r.v == nullptr) {
        return fail("state allocation failed (ring)");
      }
    }
  }
  // The full blocks' prompt pass forms the rotated part of K once per chunk
  // into a scratch sized for max_context keys (the rotating pairs are the
  // leading pairs whose factor is not the identity marker).
  for (std::uint32_t i = 0; i < config->block_count; ++i) {
    if (!config->IsFull(i)) {
      continue;
    }
    const std::size_t pairs = config->HeadDim(i) / 2;
    std::vector<float> factors(pairs, 0.0F);
    if (e.rope_factors == nullptr ||
        hipMemcpy(factors.data(), e.rope_factors, pairs * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      return fail("RoPE factor read-back failed");
    }
    const std::uint32_t rot = Gemma4RotatingPairs(factors);
    e.full_rot_pairs = rot;
    if (rot >= 1 && rot <= 256) {
      e.full_prefill_scratch_bytes =
          Gemma4AttnFullPrefillScratchBytes(ctx, config->HeadCountKv(i), rot);
      std::size_t unused = 0;
      e.full_prefill_scratch = e.Alloc<std::uint16_t>(
          e.full_prefill_scratch_bytes / sizeof(std::uint16_t), &unused);
      if (e.full_prefill_scratch == nullptr) {
        return fail("full prompt scratch allocation failed");
      }
    }
    break;
  }
  const std::size_t H = config->hidden_size;
  const std::size_t qw = static_cast<std::size_t>(config->num_heads) * 512;
  std::size_t* sb = &e.state_bytes;
  e.x = e.Alloc<float>(H, sb);
  e.h = e.Alloc<float>(H, sb);
  e.q = e.Alloc<float>(qw, sb);
  e.k = e.Alloc<float>(qw, sb);
  e.v = e.Alloc<float>(qw, sb);
  e.attn = e.Alloc<float>(qw, sb);
  e.o = e.Alloc<float>(H, sb);
  e.attn_out = e.Alloc<float>(H, sb);
  e.m = e.Alloc<float>(H, sb);
  e.dense = e.Alloc<float>(H, sb);
  e.router_in = e.Alloc<float>(H, sb);
  e.router_logits = e.Alloc<float>(config->expert_count, sb);
  e.route_w = e.Alloc<float>(config->expert_used_count, sb);
  e.route_ids = e.Alloc<std::int32_t>(config->expert_used_count, sb);
  e.moe_in = e.Alloc<float>(H, sb);
  e.moe = e.Alloc<float>(H, sb);
  e.f = e.Alloc<float>(H, sb);
  e.logits = e.Alloc<float>(config->vocab_size, sb);
  e.attn_scratch_bytes = std::max(
      Gemma4AttnDecodeScratchBytes(ctx, config->num_heads),
      Gemma4AttnVerifyScratchBytes(ctx, config->num_heads, Impl::kStepRows));
  e.attn_scratch =
      e.Alloc<std::uint8_t>(std::max<std::size_t>(e.attn_scratch_bytes, 1), sb);
  for (const void* p :
       {static_cast<const void*>(e.x), static_cast<const void*>(e.h),
        static_cast<const void*>(e.q), static_cast<const void*>(e.k),
        static_cast<const void*>(e.v), static_cast<const void*>(e.attn),
        static_cast<const void*>(e.o), static_cast<const void*>(e.attn_out),
        static_cast<const void*>(e.m), static_cast<const void*>(e.dense),
        static_cast<const void*>(e.router_in),
        static_cast<const void*>(e.router_logits),
        static_cast<const void*>(e.route_w),
        static_cast<const void*>(e.route_ids),
        static_cast<const void*>(e.moe_in), static_cast<const void*>(e.moe),
        static_cast<const void*>(e.f), static_cast<const void*>(e.logits),
        static_cast<const void*>(e.attn_scratch)}) {
    if (p == nullptr) {
      return fail("scratch allocation failed");
    }
  }
  // The tokens near the best one without reading the whole head. The session
  // has its memory by now, except for the check pass's own rows.
  if (const char* two = core::GetEnv("SUPERROC_G4_SPLIT_HEAD");
      two == nullptr || std::string_view(two) != "0") {
    std::string line;
    e.split = superroc::hip::split_head::Head::Create(
        Gemma4SplitHeadRows(e.embd.p, e.embd.type,
                            static_cast<std::size_t>(e.embd.rows),
                            static_cast<std::size_t>(e.embd.cols),
                            config->final_logit_softcapping),
        e.embd.p, e.embd.type, static_cast<std::size_t>(e.embd.rows),
        static_cast<std::size_t>(e.embd.cols),
        {.name = "gemma4",
         .beside =
             Impl::kVerifyRows * (config->vocab_size + 32 * H) * sizeof(float),
         .inputs = Impl::kStepRows},
        e.stream, &line);
    std::fprintf(stderr, "%s\n", line.c_str());
  }
  (void)hipStreamSynchronize(e.stream);
  auto engine = std::unique_ptr<Engine>(new Engine(std::move(impl)));
  if (options.warm_up) {
    // The first Prefill pays a one-time, token-count-independent setup: the
    // lazy prompt scratch (EnsurePrompt) and the cold code-object loads of
    // the prompt-only kernels. A short prompt pass here moves that cost to
    // load time. Reset() returns the session to position 0; every row this
    // pass wrote is overwritten by the next prompt as its positions become
    // reachable, and attention never reads past Position().
    // 128 rows are the fewest that take the experts' half-precision kernels.
    const std::uint32_t warm_count = std::min<std::uint32_t>(128, ctx);
    std::vector<std::int32_t> warm_tokens(warm_count, 1);
    warm_tokens[0] = 2;
    std::string warm_error;
    if (!engine->Prefill(warm_tokens.data(), warm_count, nullptr,
                         &warm_error)) {
      if (error_msg != nullptr) {
        *error_msg = "warm-up: " + warm_error;
      }
      return nullptr;
    }
    engine->Reset();
  }
  return engine;
}

bool Engine::HasTwoStageHead() const noexcept {
  return impl_->split != nullptr;
}

bool Engine::StepLogits(float* host, std::string* error_msg) const {
  const Impl& e = *impl_;
  if (host == nullptr || !e.FullHead(e.h, error_msg)) {
    return false;
  }
  if (hipMemcpyAsync(host, e.logits, e.config.vocab_size * sizeof(float),
                     hipMemcpyDeviceToHost, e.stream) != hipSuccess ||
      hipStreamSynchronize(e.stream) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("step logits copy");
    }
    return false;
  }
  return true;
}

bool Engine::DecodeStep(std::int32_t token, float* logits,
                        std::string* error_msg, std::optional<float> slack,
                        sampling::PartialLogitRow* kept) {
  Impl& e = *impl_;
  const Config& c = e.config;
  if (kept != nullptr) {
    *kept = {};
  }
  // The tap capture describes this step only (the single-row block path
  // sets row count 1).
  e.tap_verify_rows = 0;
  if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size) {
    if (error_msg != nullptr) {
      *error_msg = "token outside the vocabulary";
    }
    return false;
  }
  if (e.position >= e.options.max_context) {
    if (error_msg != nullptr) {
      *error_msg = "context full";
    }
    return false;
  }
  const bool two_stage = kept != nullptr && e.TwoStage(slack);
  if (!e.StepCore(nullptr, static_cast<std::uint32_t>(token), error_msg,
                  !two_stage)) {
    return false;
  }
  if (two_stage) {
    if (!e.split->Launch(e.h, 1, *slack, true, nullptr, e.stream) ||
        hipStreamSynchronize(e.stream) != hipSuccess) {
      if (error_msg != nullptr) {
        *error_msg = HipError("two-stage head");
      }
      return false;
    }
    if (!e.split->open()) {
      e.split->Read(0, c.vocab_size, kept);
      // More tokens in reach than the list holds: the whole row then, as for
      // an undecided pass.
      if (kept->complete) {
        ++e.position;
        return true;
      }
    }
    if (!e.FullHead(e.h, error_msg)) {
      return false;
    }
  }
  if (logits != nullptr) {
    if (hipMemcpyAsync(logits, e.logits, c.vocab_size * sizeof(float),
                       hipMemcpyDeviceToHost, e.stream) != hipSuccess) {
      if (error_msg != nullptr) {
        *error_msg = HipError("logits copy");
      }
      return false;
    }
  }
  if (hipStreamSynchronize(e.stream) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("decode step");
    }
    return false;
  }
  ++e.position;
  return true;
}

bool Engine::Generate(std::int32_t token, std::uint32_t count,
                      std::int32_t* out, std::string* error_msg) {
  Impl& e = *impl_;
  const Config& c = e.config;
  if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size ||
      count == 0 || out == nullptr ||
      static_cast<std::uint64_t>(e.position) + count > e.options.max_context) {
    if (error_msg != nullptr) {
      *error_msg = "generate arguments";
    }
    return false;
  }
  if (e.gen_tokens == nullptr) {
    // One buffer for the session's whole context: no allocation inside a
    // later (timed) call.
    std::size_t unused = 0;
    e.gen_tokens = e.Alloc<std::uint32_t>(e.options.max_context + 1, &unused);
    if (e.gen_tokens == nullptr) {
      if (error_msg != nullptr) {
        *error_msg = "generate buffer";
      }
      return false;
    }
    e.gen_capacity = e.options.max_context + 1;
  }
  const auto first = static_cast<std::uint32_t>(token);
  if (hipMemcpyAsync(e.gen_tokens, &first, sizeof(first), hipMemcpyHostToDevice,
                     e.stream) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("generate upload");
    }
    return false;
  }
  // Every step reads its token from the device and writes the next one
  // there: no host round trip between steps.
  const char* stage_env = std::getenv("GEMMA4_STAGE_TIMES");
  const bool stage_on =
      stage_env != nullptr && stage_env[0] == '1' && stage_env[1] == '\0';
  for (std::uint32_t i = 0; i < count; ++i) {
    const bool time_this = stage_on && i + 1 == count;
    if (time_this) {
      if (!e.EnsureStageEvents(error_msg)) {
        return false;
      }
      e.stage_armed = true;
      e.stage_pos = e.position;
      e.stage_count = count;
    }
    if (!e.StepCore(e.gen_tokens + i, 0, error_msg)) {
      e.stage_armed = false;
      return false;
    }
    superroc::hip::LaunchGPUArgmax(e.logits, e.gen_tokens + i + 1, c.vocab_size,
                                   e.stream);
    if (time_this) {
      e.RecIdx(3);
      e.RecIdx(1);
      e.stage_armed = false;
      e.stage_pending = true;
    }
    ++e.position;
  }
  std::vector<std::uint32_t> host(count);
  if (hipMemcpyAsync(host.data(), e.gen_tokens + 1,
                     count * sizeof(std::uint32_t), hipMemcpyDeviceToHost,
                     e.stream) != hipSuccess ||
      hipStreamSynchronize(e.stream) != hipSuccess) {
    e.stage_pending = false;
    e.stage_armed = false;
    if (error_msg != nullptr) {
      *error_msg = HipError("generate");
    }
    return false;
  }
  if (e.stage_pending) {
    e.PrintStageTimes();
    e.stage_pending = false;
  }
  for (std::uint32_t i = 0; i < count; ++i) {
    out[i] = static_cast<std::int32_t>(host[i]);
  }
  return true;
}

bool Engine::Verify(const std::int32_t* tokens, std::uint32_t n,
                    std::int32_t* argmax, float* logits, std::string* error_msg,
                    std::optional<float> slack,
                    std::vector<sampling::PartialLogitRow>* kept) {
  Impl& e = *impl_;
  if (kept != nullptr) {
    kept->clear();
  }
  const Config& c = e.config;
  const std::size_t H = c.hidden_size;
  const std::size_t V = c.vocab_size;
  // A failed Verify leaves no rows behind: clear before the checks below.
  e.verify_rows_done = 0;
  e.chunk_rows = 0;
  // The tap capture describes this pass only; the traced per-row fallback
  // never re-arms it (the batched loop sets the count when its last tap
  // fires).
  e.tap_verify_rows = 0;
  if (tokens == nullptr || argmax == nullptr || n == 0 ||
      n > Impl::kVerifyRows || e.position + n > e.options.max_context) {
    if (error_msg != nullptr) {
      *error_msg = "verify arguments";
    }
    return false;
  }
  std::uint32_t ids[Impl::kVerifyRows];
  for (std::uint32_t i = 0; i < n; ++i) {
    if (tokens[i] < 0 ||
        static_cast<std::uint32_t>(tokens[i]) >= c.vocab_size) {
      if (error_msg != nullptr) {
        *error_msg = "token outside the vocabulary";
      }
      return false;
    }
    ids[i] = static_cast<std::uint32_t>(tokens[i]);
  }
  if (e.verify_ids == nullptr) {
    std::size_t unused = 0;
    e.verify_ids = e.Alloc<std::uint32_t>(Impl::kVerifyRows, &unused);
    e.verify_argmax = e.Alloc<std::uint32_t>(Impl::kVerifyRows, &unused);
    e.verify_hidden = e.Alloc<float>(Impl::kVerifyRows * H, &unused);
    if (e.verify_ids == nullptr || e.verify_argmax == nullptr ||
        e.verify_hidden == nullptr) {
      if (error_msg != nullptr) {
        *error_msg = "verify buffers";
      }
      return false;
    }
  }
  std::optional<superroc::hip::DirectStep> direct_step;
  if (n <= Impl::kStepRows)
    direct_step.emplace(e.stream);
  if (hipMemcpyAsync(e.verify_ids, ids, n * sizeof(std::uint32_t),
                     hipMemcpyHostToDevice, e.stream) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("verify upload");
    }
    return false;
  }
  // Row i is exactly the decode step at Position() + i: its bits equal a
  // DecodeStep's. The batched path keeps that arithmetic per row while
  // reading each weight once; tracing or an injected defect keeps the
  // per-row steps below. More than kStepRows rows run as a prompt pass does:
  // one read of the weights serves all of them, and a row's bits are those of
  // reading its token as a prompt.
  const std::uint32_t pos0 = e.position;
  static const bool kVerifyTimes = [] {
    const char* env = std::getenv("GEMMA4_VERIFY_TIMES");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  const bool timing = kVerifyTimes;
  e.vstats_active =
      n <= Impl::kStepRows && (e.vstats_on || timing) && e.EnsureVerifyEvents();
  e.vstats_ids_ok = e.vstats_active;
  if (e.vstats_active) {
    e.vstats = VerifyStats{};
    e.VRec(0);
  }
  const bool batched =
      n >= 2 && !e.trace && e.options.inject == EngineInject::kNone;
  const bool wide = n > Impl::kStepRows;
  if (wide && (!batched || !e.EnsurePrompt(error_msg))) {
    return false;
  }
  std::optional<OneQueue<Impl>> queue;
  if (wide) {
    queue.emplace(e);
    if (!queue->ok) {
      return false;
    }
  }
  bool wide_open = false;  // a group of a long check's head decided nothing
  // A greedy long check wants the best token of each row and no list of those
  // near it: its head runs in half precision as its layers do.
  const bool half_head =
      wide && logits == nullptr && kept == nullptr && e.pxh != nullptr &&
      (superroc::hip::detail::IsNativeWmmaQuant(e.embd.type) ||
       e.embd.type == GgmlType::kQ8_0);
  const bool two_stage = logits == nullptr && !half_head &&
                         (batched || n == 1) && e.TwoStage(slack);
  const float* head_rows = batched ? e.vh : e.h;
  const auto launch_two_stage = [&] {
    if (e.split->Launch(head_rows, static_cast<int>(n), *slack, kept != nullptr,
                        e.verify_argmax, e.stream)) {
      return true;
    }
    if (error_msg != nullptr) {
      *error_msg = HipError("two-stage verify head");
    }
    return false;
  };
  // Each row's argmax of the logits of a batched pass.
  const auto pick_rows = [&] {
    if (!e.Check(Gemma4Softcap(e.vlogits, static_cast<std::size_t>(n) * V,
                               c.final_logit_softcapping, e.stream),
                 "Gemma4Softcap", error_msg)) {
      return false;
    }
    // One launch reads all rows in vocabulary tiles. The head has read its
    // input rows by now: they are the scratch.
    superroc::hip::LaunchBatchedGPUArgmax(
        e.vlogits, e.verify_argmax, n, V,
        std::span<float>(e.vh, static_cast<std::size_t>(n) * H), e.stream);
    return true;
  };
  // The whole head for every row of a batched pass, and each row's argmax.
  const auto whole_head = [&] {
    superroc::hip::LaunchBatchedQuantGEMMFp32(e.embd.type, e.embd.p, e.vh,
                                              e.vlogits, n, V, H, e.stream);
    e.VRec(3);
    if (hipGetLastError() != hipSuccess) {
      if (error_msg != nullptr) {
        *error_msg = HipError("verify head");
      }
      return false;
    }
    return pick_rows();
  };
  if (batched) {
    if (!e.EnsureVerifyScratch(error_msg)) {
      return false;
    }
    float* const x = wide ? e.px : e.vx;
    if (wide) {
      superroc::hip::LaunchBatchedEmbeddingLookup(
          e.embd.p, e.embd.type, e.verify_ids, x, n, H, e.stream);
    } else {
      for (std::uint32_t i = 0; i < n; ++i) {
        superroc::hip::LaunchEmbeddingLookup(
            e.embd.p, e.embd.type, e.verify_ids + i,
            x + static_cast<std::size_t>(i) * H, H, e.stream);
      }
    }
    if (!e.Check(Gemma4Scale(x, static_cast<std::size_t>(n) * H,
                             EmbeddingScale(static_cast<std::uint32_t>(H)),
                             e.stream),
                 "Gemma4Scale", error_msg)) {
      return false;
    }
    for (std::uint32_t il = 0; il < c.block_count; ++il) {
      if (wide) {
        e.prompt_checks = true;
        const bool ok = e.BlockRows(il, pos0, n, error_msg);
        e.prompt_checks = false;
        if (!ok) {
          return false;
        }
        continue;
      }
      if (!e.BlockVerify(il, pos0, n, error_msg)) {
        return false;
      }
      if (!e.tap_layers.empty()) {
        const std::size_t tap = e.TapIndex(il);
        if (tap < e.tap_layers.size()) {
          e.CaptureTaps(e.vx, tap, n, e.tap_verify);
          if (il == e.tap_layers.back()) {
            e.tap_verify_rows = n;
          }
        }
      }
    }
    if (hipMemcpyAsync(e.verify_hidden, x,
                       static_cast<std::size_t>(n) * H * sizeof(float),
                       hipMemcpyDeviceToDevice, e.stream) != hipSuccess) {
      if (error_msg != nullptr) {
        *error_msg = HipError("verify hidden copy");
      }
      return false;
    }
    superroc::hip::LaunchBatchedRMSNorm(x, e.output_norm, e.vh, nullptr, n, H,
                                        c.rms_eps, e.stream);
    head_rows = e.vh;  // allocated by now
    e.VRec(2);
    if (half_head) {
      // One read of the vocabulary serves all rows.
      superroc::hip::LaunchFloatToFp16(
          e.vh, e.pxh, static_cast<std::size_t>(n) * H, e.stream);
      superroc::hip::LaunchBatchedQuantGEMMFp16(e.embd.type, e.embd.p, e.pxh,
                                                e.vlogits, n, V, H, e.stream);
      if (!pick_rows()) {
        return false;
      }
    } else if (two_stage && wide) {
      // The two-stage head takes kStepRows rows a launch, and its result is
      // read before the next one.
      if (kept != nullptr) {
        kept->resize(n);
      }
      for (std::uint32_t first = 0; first < n && !wide_open;
           first += Impl::kStepRows) {
        const std::uint32_t rows = std::min(Impl::kStepRows, n - first);
        if (!e.split->Launch(e.vh + static_cast<std::size_t>(first) * H,
                             static_cast<int>(rows), *slack, kept != nullptr,
                             e.verify_argmax + first, e.stream) ||
            hipStreamSynchronize(e.stream) != hipSuccess) {
          if (error_msg != nullptr) {
            *error_msg = HipError("two-stage verify head");
          }
          return false;
        }
        wide_open = e.split->open();
        for (std::uint32_t r = 0; kept != nullptr && !wide_open && r < rows;
             ++r) {
          e.split->Read(static_cast<int>(r), V, &(*kept)[first + r]);
        }
      }
    } else if (two_stage) {
      if (!launch_two_stage()) {
        return false;
      }
      e.VRec(3);
    } else if (!whole_head()) {
      return false;
    }
    if (logits != nullptr &&
        hipMemcpyAsync(logits, e.vlogits,
                       static_cast<std::size_t>(n) * V * sizeof(float),
                       hipMemcpyDeviceToHost, e.stream) != hipSuccess) {
      if (error_msg != nullptr) {
        *error_msg = HipError("verify logits copy");
      }
      return false;
    }
    e.position = pos0 + n;
  } else {
    for (std::uint32_t i = 0; i < n; ++i) {
      if (!e.StepCore(e.verify_ids + i, 0, error_msg, !two_stage)) {
        e.position = pos0;
        return false;
      }
      if (hipMemcpyAsync(e.verify_hidden + static_cast<std::size_t>(i) * H, e.x,
                         H * sizeof(float), hipMemcpyDeviceToDevice,
                         e.stream) != hipSuccess) {
        e.position = pos0;
        return false;
      }
      if (two_stage) {
        if (!launch_two_stage()) {
          e.position = pos0;
          return false;
        }
      } else {
        superroc::hip::LaunchGPUArgmax(e.logits, e.verify_argmax + i, V,
                                       e.stream);
      }
      if (logits != nullptr &&
          hipMemcpyAsync(logits + static_cast<std::size_t>(i) * V, e.logits,
                         V * sizeof(float), hipMemcpyDeviceToHost,
                         e.stream) != hipSuccess) {
        e.position = pos0;
        return false;
      }
      ++e.position;
    }
  }
  e.VRec(1);
  std::uint32_t host[Impl::kVerifyRows];
  if (hipMemcpyAsync(host, e.verify_argmax, n * sizeof(std::uint32_t),
                     hipMemcpyDeviceToHost, e.stream) != hipSuccess ||
      hipStreamSynchronize(e.stream) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("verify");
    }
    return false;
  }
  const bool decided = two_stage && !(wide ? wide_open : e.split->open());
  if (two_stage && !decided) {
    // Too many tokens near the best one, or a value that is not finite.
    if (batched) {
      if (!whole_head()) {
        return false;
      }
    } else {
      if (!e.FullHead(e.h, error_msg)) {
        return false;
      }
      superroc::hip::LaunchGPUArgmax(e.logits, e.verify_argmax, V, e.stream);
    }
    if (hipMemcpyAsync(host, e.verify_argmax, n * sizeof(std::uint32_t),
                       hipMemcpyDeviceToHost, e.stream) != hipSuccess ||
        hipStreamSynchronize(e.stream) != hipSuccess) {
      if (error_msg != nullptr) {
        *error_msg = HipError("verify");
      }
      return false;
    }
  }
  if (decided && kept != nullptr && !wide) {
    kept->resize(n);
    for (std::uint32_t i = 0; i < n; ++i) {
      e.split->Read(static_cast<int>(i), V, &(*kept)[i]);
    }
  }
  bool stats_filled = false;
  if (e.vstats_active) {
    e.FillVerifyStats(n, pos0, batched);
    e.vstats_active = false;
    stats_filled = true;
  }
  if (timing && stats_filled && e.vstats.total_ms >= 0.0F) {
    std::printf("VERIFY-TIME n %u ms %.3f\n", n,
                static_cast<double>(e.vstats.total_ms));
    std::printf(
        "VERIFY-PARTS rows=%u total_ms=%.2f shared_ms=%.2f kv_ms=%.2f "
        "experts_ms=%.2f head_ms=%.2f shared_gb=%.2f kv_gb=%.2f "
        "experts_gb=%.2f head_gb=%.2f\n",
        n, double(e.vstats.total_ms), double(e.vstats.shared_ms),
        double(e.vstats.kv_ms), double(e.vstats.experts_ms),
        double(e.vstats.head_ms), double(e.vstats.shared_bytes) / 1e9,
        double(e.vstats.kv_bytes) / 1e9, double(e.vstats.experts_bytes) / 1e9,
        double(e.vstats.head_bytes) / 1e9);
    std::fflush(stdout);
  }
  for (std::uint32_t i = 0; i < n; ++i) {
    argmax[i] = static_cast<std::int32_t>(host[i]);
  }
  e.verify_rows_done = n;
  e.verify_logits = decided   ? nullptr
                    : batched ? e.vlogits
                    : n == 1  ? e.logits
                              : nullptr;
  e.verify_head_rows = decided ? head_rows : nullptr;
  return true;
}

bool Engine::CopyVerifyLogits(std::uint32_t row, float* host,
                              std::string* error_msg) const {
  const Impl& e = *impl_;
  const std::size_t vocab = e.config.vocab_size;
  if (host == nullptr || row >= e.verify_rows_done ||
      (e.verify_logits == nullptr && e.verify_head_rows == nullptr)) {
    if (error_msg != nullptr) {
      *error_msg = "no logits of that verify row";
    }
    return false;
  }
  const float* from = e.logits;
  if (e.verify_head_rows != nullptr) {
    if (!e.FullHead(e.verify_head_rows +
                        static_cast<std::size_t>(row) * e.config.hidden_size,
                    error_msg)) {
      return false;
    }
  } else {
    from = e.verify_logits + row * vocab;
  }
  if (hipMemcpyAsync(host, from, vocab * sizeof(float), hipMemcpyDeviceToHost,
                     e.stream) != hipSuccess ||
      hipStreamSynchronize(e.stream) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("verify row logits copy");
    }
    return false;
  }
  return true;
}

const float* Engine::VerifyHidden(std::uint32_t row) const noexcept {
  const Impl& e = *impl_;
  if (e.verify_hidden == nullptr || row >= e.verify_rows_done) {
    return nullptr;
  }
  return e.verify_hidden + static_cast<std::size_t>(row) * e.config.hidden_size;
}

const float* Engine::PromptHidden() const noexcept {
  const Impl& e = *impl_;
  if (e.chunk_rows == 0 || e.chunk_begin + e.chunk_rows != e.position) {
    return nullptr;
  }
  return e.px +
         static_cast<std::size_t>(e.chunk_rows - 1) * e.config.hidden_size;
}

void Engine::SetVerifyStats(bool on) {
  impl_->vstats_on = on;
}

bool Engine::EnableTapCapture(std::span<const std::uint32_t> layers,
                              std::string* error_msg) {
  return impl_->EnableTaps(layers, error_msg);
}

void Engine::DisableTapCapture() noexcept {
  impl_->DisableTaps();
}

const float* Engine::VerifyTapsRow(std::uint32_t row) const noexcept {
  const Impl& e = *impl_;
  if (e.tap_verify == nullptr || row >= e.tap_verify_rows) {
    return nullptr;
  }
  return e.tap_verify + static_cast<std::size_t>(row) * e.tap_layers.size() *
                            e.config.hidden_size;
}

bool Engine::CopyPromptTaps(std::size_t first_row, std::span<float> out,
                            std::string* error_msg) const {
  const Impl& e = *impl_;
  const std::size_t width = e.tap_layers.size() * e.config.hidden_size;
  const std::size_t rows = width == 0 ? 0 : out.size() / width;
  if (e.tap_prompt == nullptr || rows == 0 || out.size() % width != 0 ||
      first_row > e.tap_prompt_rows || rows > e.tap_prompt_rows - first_row) {
    if (error_msg != nullptr) {
      *error_msg = "the chunk did not capture these rows";
    }
    return false;
  }
  if (hipStreamSynchronize(e.stream) != hipSuccess ||
      hipMemcpy(out.data(), e.tap_prompt + first_row * width,
                out.size() * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("prompt tap copy");
    }
    return false;
  }
  return true;
}

std::uint32_t Engine::PromptTapRows() const noexcept {
  return impl_->tap_prompt_rows;
}

const std::vector<std::uint32_t>& Engine::TapLayers() const noexcept {
  return impl_->tap_layers;
}

bool Engine::LastVerifyStats(VerifyStats* out) const {
  if (out == nullptr || impl_->vstats.rows == 0) {
    return false;
  }
  *out = impl_->vstats;
  return true;
}

bool Engine::DrafterView(MtpTargetView* out) const {
  const Impl& e = *impl_;
  const Config& c = e.config;
  if (out == nullptr) {
    return false;
  }
  // The drafter reads the target's last sliding block (28) and last full
  // block (29): the highest block of each kind in the pattern.
  std::uint32_t swa = c.block_count;
  std::uint32_t full = c.block_count;
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    if (c.IsFull(b)) {
      full = b;
    } else {
      swa = b;
    }
  }
  if (swa == c.block_count || full == c.block_count ||
      e.rings[swa].k == nullptr || e.rings[swa].v == nullptr ||
      e.planes[full].vhat == nullptr || e.layers[full].k_norm == nullptr ||
      e.embd.p == nullptr) {
    return false;
  }
  out->swa = e.rings[swa];
  out->full = e.planes[full];
  out->full_k_norm = e.layers[full].k_norm;
  out->embd = e.embd.p;
  out->embd_type = e.embd.type;
  out->target_hidden = c.hidden_size;
  return true;
}

bool Engine::GenerateDrafted(MtpGpu& drafter, std::int32_t token,
                             std::uint32_t count, std::uint32_t depth,
                             std::int32_t* out, DraftStats* stats,
                             std::string* error_msg) {
  Impl& e = *impl_;
  const Config& c = e.config;
  // One cycle verifies depth + 1 rows as decode steps.
  if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size ||
      count == 0 || depth > Impl::kStepRows - 1 || out == nullptr ||
      static_cast<std::uint64_t>(e.position) + count > e.options.max_context) {
    if (error_msg != nullptr) {
      *error_msg = "drafted generate arguments";
    }
    return false;
  }
  MtpTargetView view;
  if (!DrafterView(&view)) {
    if (error_msg != nullptr) {
      *error_msg = "no drafter view of this session";
    }
    return false;
  }
  if (stats != nullptr) {
    *stats = DraftStats{};
  }
  std::int32_t id_last = token;
  // The pre-output-norm hidden row of the last committed row; null until
  // the first (undrafted) row of this call produces one. It points into
  // the verify buffer, which the next Verify overwrites only after the
  // draft that reads it, so it is used in place.
  const float* h = nullptr;
  std::uint32_t done = 0;
  while (done < count) {
    const std::uint32_t remaining = count - done;
    const std::uint32_t d = h == nullptr ? 0 : std::min(depth, remaining - 1);
    std::int32_t drafts[Impl::kVerifyRows - 1];
    if (d > 0 && !drafter.Draft(view, id_last, h, e.position, d, drafts,
                                e.stream, error_msg)) {
      return false;
    }
    std::int32_t rows_in[Impl::kVerifyRows];
    std::int32_t argmax[Impl::kVerifyRows];
    rows_in[0] = id_last;
    for (std::uint32_t i = 0; i < d; ++i) {
      rows_in[i + 1] = drafts[i];
    }
    if (!Verify(rows_in, d + 1, argmax, nullptr, error_msg)) {
      return false;
    }
    // Draft i is confirmed when it is the argmax of the row before it;
    // the first unconfirmed draft and everything after it roll back. The
    // kept rows are 0 .. a, and their argmax values are this cycle's
    // tokens: the confirmed drafts, then row a's own argmax (the
    // correction, or the bonus token when every draft matched).
    std::uint32_t a = 0;
    while (a < d && drafts[a] == argmax[a]) {
      ++a;
    }
    h = VerifyHidden(a);
    if (h == nullptr || (d > a && !Rollback(d - a))) {
      if (error_msg != nullptr) {
        *error_msg = "drafted generate: verify state";
      }
      return false;
    }
    for (std::uint32_t i = 0; i <= a; ++i) {
      out[done++] = argmax[i];
    }
    drafter.ObserveEmitted(argmax, a + 1);
    id_last = argmax[a];
    if (stats != nullptr) {
      stats->cycles += 1;
      stats->drafted += d;
      stats->accepted += a;
    }
  }
  return true;
}

bool Engine::CopyFinalNormRow(float* host, std::string* error_msg) const {
  const Impl& e = *impl_;
  if (host == nullptr ||
      hipMemcpyAsync(host, e.h, e.config.hidden_size * sizeof(float),
                     hipMemcpyDeviceToHost, e.stream) != hipSuccess ||
      hipStreamSynchronize(e.stream) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = "final-norm row copy";
    }
    return false;
  }
  return true;
}

void Engine::SetPositionForBench(std::uint32_t position) noexcept {
  impl_->live_prefix.reset();
  impl_->position = std::min(position, impl_->options.max_context);
  impl_->chunk_rows = 0;
}

bool Engine::RunAttention(std::uint32_t block, std::uint32_t pos,
                          const float* q_row, float* out_row,
                          std::string* error_msg) {
  Impl& e = *impl_;
  const Config& c = e.config;
  if (block >= c.block_count || pos >= e.options.max_context ||
      q_row == nullptr || out_row == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "attention stage arguments";
    }
    return false;
  }
  const auto nq = static_cast<std::uint32_t>(c.num_heads);
  const std::size_t width = static_cast<std::size_t>(nq) * c.HeadDim(block);
  if (hipMemcpyAsync(e.q, q_row, width * sizeof(float), hipMemcpyHostToDevice,
                     e.stream) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("attention stage upload");
    }
    return false;
  }
  const Gemma4Status st =
      c.IsFull(block)
          ? Gemma4AttnFullDecode(e.q, e.planes[block], e.layers[block].k_norm,
                                 e.FullRope(block), pos, nq, e.attn,
                                 e.attn_scratch, e.attn_scratch_bytes, e.stream)
          : Gemma4AttnSlidingDecode(e.q, e.SlidingRing(block), pos, nq, e.attn,
                                    e.attn_scratch, e.attn_scratch_bytes,
                                    e.stream);
  if (!e.Check(st, "attention stage", error_msg)) {
    return false;
  }
  if (hipMemcpyAsync(out_row, e.attn, width * sizeof(float),
                     hipMemcpyDeviceToHost, e.stream) != hipSuccess ||
      hipStreamSynchronize(e.stream) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("attention stage");
    }
    return false;
  }
  return true;
}

bool Engine::RunRoute(std::uint32_t block, const float* logits_row,
                      std::int32_t* ids, float* weights,
                      std::string* error_msg) {
  Impl& e = *impl_;
  const Config& c = e.config;
  if (block >= c.block_count || logits_row == nullptr || ids == nullptr ||
      weights == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "route stage arguments";
    }
    return false;
  }
  const std::size_t E = c.expert_count;
  const std::size_t K = c.expert_used_count;
  if (E == 0) {
    if (error_msg != nullptr) {
      *error_msg = "route stage on a dense model";
    }
    return false;
  }
  if (hipMemcpyAsync(e.router_logits, logits_row, E * sizeof(float),
                     hipMemcpyHostToDevice, e.stream) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("route stage upload");
    }
    return false;
  }
  if (!e.Check(Gemma4RouteRows(e.router_logits, e.ExpertScale(block), 1,
                               static_cast<std::uint32_t>(E),
                               static_cast<std::uint32_t>(K), e.route_ids,
                               e.route_w, e.stream),
               "route stage", error_msg)) {
    return false;
  }
  if (hipMemcpyAsync(ids, e.route_ids, K * sizeof(std::int32_t),
                     hipMemcpyDeviceToHost, e.stream) != hipSuccess ||
      hipMemcpyAsync(weights, e.route_w, K * sizeof(float),
                     hipMemcpyDeviceToHost, e.stream) != hipSuccess ||
      hipStreamSynchronize(e.stream) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("route stage");
    }
    return false;
  }
  return true;
}

bool Engine::RunExperts(std::uint32_t block, const float* moe_in_row,
                        const std::int32_t* ids, const float* weights,
                        float* out_row, std::string* error_msg) {
  Impl& e = *impl_;
  const Config& c = e.config;
  if (block >= c.block_count || moe_in_row == nullptr || ids == nullptr ||
      weights == nullptr || out_row == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "experts stage arguments";
    }
    return false;
  }
  const std::size_t H = c.hidden_size;
  const std::size_t E = c.expert_count;
  const std::size_t K = c.expert_used_count;
  if (E == 0) {
    if (error_msg != nullptr) {
      *error_msg = "experts stage on a dense model";
    }
    return false;
  }
  // Gate calibration: the experts consume the two highest weights swapped.
  std::vector<float> swapped;
  const float* route_w_host = weights;
  if (e.options.inject == EngineInject::kExpertWeightSwap && K >= 2) {
    swapped.assign(weights, weights + K);
    std::swap(swapped[0], swapped[1]);
    route_w_host = swapped.data();
  }
  // Gate calibration of the experts stage: wrong expert weights on a few
  // rows or on the lowest-weight slot (the routed ids the gate compares stay
  // the twin's; only the experts consume the changed ids).
  std::vector<std::int32_t> moved;
  const std::int32_t* ids_host = ids;
  if (e.options.inject == EngineInject::kExpertEighthWrong && K >= 8) {
    moved.assign(ids, ids + K);
    moved[7] = static_cast<std::int32_t>((moved[7] + 1) % E);
    ids_host = moved.data();
  } else if (e.options.inject == EngineInject::kExpertOneIdWrong) {
    if (e.inject_expert_id < 0) {
      e.inject_expert_id = ids[0];
    }
    moved.assign(ids, ids + K);
    for (std::size_t s = 0; s < K; ++s) {
      if (moved[s] == e.inject_expert_id) {
        moved[s] = static_cast<std::int32_t>((moved[s] + 1) % E);
      }
    }
    ids_host = moved.data();
  }
  if (hipMemcpyAsync(e.moe_in, moe_in_row, H * sizeof(float),
                     hipMemcpyHostToDevice, e.stream) != hipSuccess ||
      hipMemcpyAsync(e.route_ids, ids_host, K * sizeof(std::int32_t),
                     hipMemcpyHostToDevice, e.stream) != hipSuccess ||
      hipMemcpyAsync(e.route_w, route_w_host, K * sizeof(float),
                     hipMemcpyHostToDevice, e.stream) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("experts stage upload");
    }
    return false;
  }
  const DevLayer& l = e.layers[block];
  if (!e.Check(
          Gemma4ExpertGeluDecode(
              KernelType(l.gate_up_exps.type), l.gate_up_exps.p, l.down_exps.p,
              e.moe_in, e.route_ids, e.route_w, static_cast<std::uint32_t>(K),
              static_cast<std::uint32_t>(E), static_cast<std::uint32_t>(H),
              static_cast<std::uint32_t>(c.expert_feed_forward_length), e.moe,
              e.stream),
          "experts stage", error_msg)) {
    return false;
  }
  if (hipMemcpyAsync(out_row, e.moe, H * sizeof(float), hipMemcpyDeviceToHost,
                     e.stream) != hipSuccess ||
      hipStreamSynchronize(e.stream) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("experts stage");
    }
    return false;
  }
  return true;
}

bool Engine::Prefill(const std::int32_t* tokens, std::size_t count,
                     float* logits, std::string* error_msg) {
  Impl& e = *impl_;
  const Config& c = e.config;
  // The prompt taps describe this pass only.
  e.tap_prompt_rows = 0;
  e.chunk_rows = 0;
  if (tokens == nullptr || count == 0 ||
      e.position + count > e.options.max_context) {
    if (error_msg != nullptr) {
      *error_msg = "prompt does not fit the session";
    }
    return false;
  }
  for (std::size_t i = 0; i < count; ++i) {
    if (tokens[i] < 0 ||
        static_cast<std::uint32_t>(tokens[i]) >= c.vocab_size) {
      if (error_msg != nullptr) {
        *error_msg = "token outside the vocabulary";
      }
      return false;
    }
  }
  if (!e.EnsurePrompt(error_msg)) {
    return false;
  }
  const OneQueue queue(e);
  if (!queue.ok) {
    if (error_msg != nullptr) {
      *error_msg = HipError("prompt pass");
    }
    return false;
  }
#if defined(ENGINE_ENABLE_HIP)
  if (e.npu_ != nullptr) {
    e.npu_->SetStream(e.stream);
  }
#endif
  const std::size_t H = c.hidden_size;
  const std::size_t pass_rows = PromptPassRows(c);
  std::size_t done = 0;
  while (done < count) {
    const auto n =
        static_cast<std::uint32_t>(std::min(count - done, pass_rows));
    e.chunk_rows = 0;  // px takes this chunk's rows from here on
    if (G4PromptQueue()) {
      if (hipMemcpyAsync(e.pids, tokens + done, n * sizeof(std::int32_t),
                         hipMemcpyHostToDevice, e.stream) != hipSuccess) {
        if (error_msg != nullptr) {
          *error_msg = HipError("token ids");
        }
        return false;
      }
      superroc::hip::LaunchBatchedEmbeddingLookup(
          e.embd.p, e.embd.type, reinterpret_cast<const std::uint32_t*>(e.pids),
          e.px, n, H, e.stream);
    } else {
      for (std::uint32_t r = 0; r < n; ++r) {
        superroc::hip::LaunchEmbeddingLookup(
            e.embd.p, e.embd.type, static_cast<std::uint32_t>(tokens[done + r]),
            e.px + static_cast<std::size_t>(r) * H, H, e.stream);
      }
    }
    if (!e.Check(Gemma4Scale(e.px, n * H,
                             EmbeddingScale(static_cast<std::uint32_t>(H)),
                             e.stream),
                 "Gemma4Scale", error_msg)) {
      return false;
    }
    e.EmitRows(-1, "inp_scaled", e.px, H, n);
#if defined(ENGINE_ENABLE_HIP)
    if (e.npu_ != nullptr) {
      e.npu_->ResetPass();
    }
#endif
    for (std::uint32_t il = 0; il < c.block_count; ++il) {
      const auto go = e.pacer.BeforeLayer(il, e.stream);
      if (go != superroc::hip::PassPacer::Go::kOn) {
        // The layers already queued write into the session's rows.
        (void)hipStreamSynchronize(e.stream);
        if (error_msg != nullptr) {
          *error_msg = go == superroc::hip::PassPacer::Go::kCancelled
                           ? "cancelled"
                           : "a layer event failed";
        }
        return false;
      }
      if (!e.BlockRows(il, e.position, n, error_msg)) {
        return false;
      }
    }
    e.chunk_begin = e.position;
    e.chunk_rows = n;
    e.position += n;
    done += n;
    if (done == count) {
      // Trace only: the traced head covers every prompt row (the outside
      // records' head tensors have one row per token); the engine's own
      // head below stays the last row alone.
      if (e.trace) {
        if (!e.EnsureTraceHead(n, error_msg)) {
          return false;
        }
        superroc::hip::LaunchBatchedRMSNorm(e.px, e.output_norm, e.trace_head,
                                            nullptr, n, H, c.rms_eps, e.stream);
        e.EmitRows(-1, "result_norm", e.trace_head, H, n);
        for (std::uint32_t r = 0; r < n; ++r) {
          e.Gemv(e.embd, e.trace_head + static_cast<std::size_t>(r) * H,
                 e.trace_logits + static_cast<std::size_t>(r) * c.vocab_size);
        }
        if (!e.Check(Gemma4Softcap(e.trace_logits,
                                   static_cast<std::size_t>(n) * c.vocab_size,
                                   c.final_logit_softcapping, e.stream),
                     "Gemma4Softcap", error_msg)) {
          return false;
        }
        e.EmitRows(-1, "result_output", e.trace_logits, c.vocab_size, n);
        if (e.trace_failed) {
          if (error_msg != nullptr) {
            *error_msg = "a traced copy failed";
          }
          return false;
        }
      }
      // The head on the last row only.
      superroc::hip::LaunchRMSNorm(e.px + static_cast<std::size_t>(n - 1) * H,
                                   e.output_norm, e.h, H, c.rms_eps, e.stream);
      e.Gemv(e.embd, e.h, e.logits);
      if (!e.Check(Gemma4Softcap(e.logits, c.vocab_size,
                                 c.final_logit_softcapping, e.stream),
                   "Gemma4Softcap", error_msg)) {
        return false;
      }
      if (logits != nullptr &&
          hipMemcpyAsync(logits, e.logits, c.vocab_size * sizeof(float),
                         hipMemcpyDeviceToHost, e.stream) != hipSuccess) {
        if (error_msg != nullptr) {
          *error_msg = HipError("logits copy");
        }
        return false;
      }
    }
    if (hipStreamSynchronize(e.stream) != hipSuccess) {
      if (error_msg != nullptr) {
        *error_msg = HipError("prompt pass");
      }
      return false;
    }
#if defined(ENGINE_ENABLE_HIP)
    if (e.npu_ != nullptr && !e.npu_->EndPass(n)) {
      if (error_msg != nullptr) {
        *error_msg = "npu prefill failed";
      }
      return false;
    }
#endif
  }
  return true;
}

bool Engine::LoadKvHistory(std::uint32_t block, std::uint32_t rows,
                           const float* k, const float* v,
                           std::string* error_msg) {
  Impl& e = *impl_;
  const Config& c = e.config;
  if (block >= c.block_count || rows > e.options.max_context ||
      (!c.IsFull(block) && rows > kRingRows)) {
    if (error_msg != nullptr) {
      *error_msg = "history out of range";
    }
    return false;
  }
  const std::size_t width =
      static_cast<std::size_t>(c.HeadCountKv(block)) * c.HeadDim(block);
  std::vector<std::uint16_t> half(static_cast<std::size_t>(rows) * width);
  const auto to_half = [&](const float* src) {
    for (std::size_t i = 0; i < half.size(); ++i) {
      half[i] = quant::FloatToFp16(src[i]);
    }
  };
  if (hipStreamSynchronize(e.stream) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("history sync");
    }
    return false;
  }
  const std::size_t row_bytes = width * sizeof(std::uint16_t);
  bool ok = true;
  if (c.IsFull(block)) {
    to_half(v);  // V-hat; K is formed from it on read
    e.live_prefix.reset();
    ok = hipMemcpy(e.planes[block].vhat, half.data(), rows * row_bytes,
                   hipMemcpyHostToDevice) == hipSuccess;
  } else {
    const Gemma4RingView& r = e.rings[block];
    to_half(k);
    ok = RingCopy(reinterpret_cast<std::uint8_t*>(r.k),
                  reinterpret_cast<std::uint8_t*>(half.data()), 0, rows, r.rows,
                  row_bytes, false);
    to_half(v);
    ok = ok && RingCopy(reinterpret_cast<std::uint8_t*>(r.v),
                        reinterpret_cast<std::uint8_t*>(half.data()), 0, rows,
                        r.rows, row_bytes, false);
  }
  if (!ok && error_msg != nullptr) {
    *error_msg = HipError("history upload");
  }
  return ok;
}

bool Engine::RunBlock(std::uint32_t block, std::uint32_t pos,
                      const float* input_row, float* output_row,
                      std::string* error_msg) {
  Impl& e = *impl_;
  const std::size_t H = e.config.hidden_size;
  if (block >= e.config.block_count || pos >= e.options.max_context) {
    if (error_msg != nullptr) {
      *error_msg = "block or position out of range";
    }
    return false;
  }
  if (hipMemcpyAsync(e.x, input_row, H * sizeof(float), hipMemcpyHostToDevice,
                     e.stream) != hipSuccess ||
      !e.Block(block, pos, error_msg) ||
      hipMemcpyAsync(output_row, e.x, H * sizeof(float), hipMemcpyDeviceToHost,
                     e.stream) != hipSuccess ||
      hipStreamSynchronize(e.stream) != hipSuccess) {
    if (error_msg != nullptr && error_msg->empty()) {
      *error_msg = HipError("block");
    }
    return false;
  }
  return true;
}

}  // namespace superroc::models::gemma4::gpu
