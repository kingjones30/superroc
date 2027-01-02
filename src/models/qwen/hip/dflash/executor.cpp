#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "src/core/env.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/snapshot_transfer.hpp"
#include "src/models/qwen/dflash_weights.hpp"
#include "src/models/qwen/hip/dense_fp5.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/dflash/draft_vocab_gate.hpp"
#include "src/models/qwen/hip/dflash/dspark_sampling.hpp"
#include "src/models/qwen/hip/fp4_launch.hpp"
#include "src/models/qwen/hip/kernels/dflash_kernels.hpp"
#include "src/models/qwen/hip/mtp/detail/allocation.hpp"
#include "src/models/qwen/hip/ops.hpp"

namespace superroc::hip {
namespace {

constexpr std::array<std::uint8_t, 8> kDFlashGpuPersistentMagic = {
    'G', 'D', 'F', 'G', 'P', 'U', '0', '1'};
constexpr std::uint32_t kDFlashGpuPersistentVersion = 2;
constexpr std::size_t kDFlashGpuPersistentHeaderBytes = 64;

[[nodiscard]] bool DsparkEnvOn(const char* name) {
  const char* value = ::superroc::core::GetEnv(name);
  return value != nullptr && value[0] != '\0' &&
         !(value[0] == '0' && value[1] == '\0');
}

[[nodiscard]] bool DsparkEnvOff(const char* name) {
  const char* value = ::superroc::core::GetEnv(name);
  return value != nullptr && value[0] == '0' && value[1] == '\0';
}

// SUPERROC_DRAFT_VOCAB_FALLBACK=1 only (read once). While off every request
// drafts through its configured head (the trim when active, else the full
// head); while on the opt-in table takes over for greedy requests decoding
// alone or in a jointly planned batch, still through the trim when any of
// those is false, and does not change an emitted token: a cycle that
// cannot use the table proposes what the full head would propose.
[[nodiscard]] bool DraftVocabFallbackEnabled() {
  static const bool enabled = DraftVocabFallbackEnvOn(
      ::superroc::core::GetEnv("SUPERROC_DRAFT_VOCAB_FALLBACK"));
  return enabled;
}

// SUPERROC_DFLASH_SHORTLIST_CAP (read once): rows rescored per proposal
// row on the 2-bit shortlist route. Unset keeps 64; 0 rescues
// every per-chunk partial; a value that is not a multiple of the
// selector top-k within [top-k, 256] also keeps 64.
[[nodiscard]] std::uint32_t ShortlistCap(std::uint32_t selector_top_k) {
  static const long raw = [] {
    const char* value =
        ::superroc::core::GetEnv("SUPERROC_DFLASH_SHORTLIST_CAP");
    if (value == nullptr || value[0] == '\0') {
      return -1L;
    }
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    return (end == value || *end != '\0' || parsed < 0 || parsed > 256)
               ? -1L
               : parsed;
  }();
  if (raw < 0) {
    return 64U;
  }
  const auto cap = static_cast<std::uint32_t>(raw);
  return cap == 0U || (cap >= selector_top_k && cap % selector_top_k == 0U)
             ? cap
             : 64U;
}

// SUPERROC_DFLASH_RADIX (read once): the capped 2-bit shortlist forms
// its top-cap by radix select; =0 keeps the per-chunk
// partial scan + merge form for same-binary A/B runs.
[[nodiscard]] bool RadixShortlistEnabled() {
  static const bool enabled = !DsparkEnvOff("SUPERROC_DFLASH_RADIX");
  return enabled;
}

// Bench-only layers sub-split:
// SUPERROC_DFLASH_BENCH_NO_ATTN=1 skips the wave attention launch,
// SUPERROC_DFLASH_BENCH_NO_GEMM=1 makes RunBlockGemm a no-op. Both
// default off (env unset) so production legs are untouched; the bench
// legs that set them draft garbage and are timing-only, never gated.
[[nodiscard]] bool BenchSkipDflashAttn() {
  static const bool skip = DsparkEnvOn("SUPERROC_DFLASH_BENCH_NO_ATTN");
  return skip;
}

// Rows-shared split-K attention:
// SUPERROC_DFLASH_ATTN_ROWS=1 routes block attention through
// LaunchDFlashNonCausalAttentionSplitRows (one K/V load shared by the block
// rows) wherever the shape fits and the history is window-truncated. The
// An A/B sized it: below the window the rows route loses (layers d=7
// +0.124 ms at 1,615 tok: the wave's L2-hot re-reads are already near the
// floor), at the full window it wins (d=7 -0.78 ms at 28,640 tok).
// Default off so a binary built with this change behaves exactly as before
// until the served setup sets the env.
[[nodiscard]] bool UseDflashAttnRows() {
  static const bool on = DsparkEnvOn("SUPERROC_DFLASH_ATTN_ROWS");
  return on;
}

[[nodiscard]] bool BenchSkipDflashGemm() {
  static const bool skip = DsparkEnvOn("SUPERROC_DFLASH_BENCH_NO_GEMM");
  return skip;
}

// SUPERROC_DFLASH_SELECTOR_SPLIT=1: merged-row split selector (Part A).
// Default off: the unsplit selector launch runs exactly as before.
[[nodiscard]] bool SelectorSplitEnabled() {
  static const bool on = DsparkEnvOn("SUPERROC_DFLASH_SELECTOR_SPLIT");
  return on;
}

// SUPERROC_DFLASH_CONV_FUSE=1: conv + residual add + RMSNorm as one
// launch, twice per layer (Part B). Default off.
[[nodiscard]] bool ConvFuseEnabled() {
  static const bool on = DsparkEnvOn("SUPERROC_DFLASH_CONV_FUSE");
  return on;
}

// SUPERROC_DFLASH_SILU_FOLD=1: SiLU multiply in the up projection's
// epilogue instead of its own launch (Part B). Default off.
[[nodiscard]] bool SiluFoldEnabled() {
  static const bool on = DsparkEnvOn("SUPERROC_DFLASH_SILU_FOLD");
  return on;
}

// SUPERROC_DFLASH_DIRECT=1: draft pass replayed from a captured
// DirectProgram (Part C). Default off.
[[nodiscard]] bool DirectDraftEnabled() {
  static const bool on = DsparkEnvOn("SUPERROC_DFLASH_DIRECT");
  return on;
}

// SUPERROC_DFLASH_PUBLISH=1: drafts read from coherent host memory
// written by the publish kernel (Part C). Default off; a captured pass
// always ends with the publish kernel, since its queue has no copy
// the host could wait on instead.
[[nodiscard]] bool PublishDraftsEnabled() {
  static const bool on = DsparkEnvOn("SUPERROC_DFLASH_PUBLISH");
  return on;
}

[[nodiscard]] float DsparkEnvFloat(const char* name, float fallback) {
  const char* value = ::superroc::core::GetEnv(name);
  if (value == nullptr || value[0] == '\0') {
    return fallback;
  }
  char* end = nullptr;
  const float parsed = std::strtof(value, &end);
  if (end == value || !std::isfinite(parsed)) {
    return fallback;
  }
  return parsed;
}

[[nodiscard]] bool DsparkAnchorLayout(const speculative::QwenDFlashConfig& df) {
  // 27B has_selector stays on the DFlash layout (block_size-1, skip slot 0).
  // DSpark follows GGUF sample_from_anchor; SUPERROC_DSPARK_ANCHOR_LAYOUT=0
  // reverts.
  return !df.has_selector && df.sample_from_anchor &&
         !DsparkEnvOff("SUPERROC_DSPARK_ANCHOR_LAYOUT");
}

// GPU spans inside one ForwardBlock, behind SUPERROC_DSPARK_STEP_PROF=1.
// Events sit on the drafter stream; elapsed times are taken after the existing
// hipStreamSynchronize so the default path (env unset) is unchanged.
void DsparkProfAtexit();

struct DsparkStepProf {
  bool on{false};
  bool inited{false};
  hipEvent_t ev[6]{};
  double layers_ms{0};
  double unembed_ms{0};
  double markov_ms{0};
  double d2h_ms{0};
  // Sub-split of the markov span: ev[5] sits
  // between the selector-hidden GEMM and the selector batch, so
  // selgemm = ev[2]->ev[5] and select = ev[5]->ev[3].
  double selgemm_ms{0};
  double select_ms{0};
  std::uint64_t steps{0};
  std::uint64_t drafts{0};

  void Ensure() {
    if (inited) {
      return;
    }
    inited = true;
    on = DsparkEnvOn("SUPERROC_DSPARK_STEP_PROF");
    if (!on) {
      return;
    }
    for (hipEvent_t& event : ev) {
      HIP_CHECK(hipEventCreate(&event));
    }
    std::atexit(DsparkProfAtexit);
  }

  void Dump() const {
    if (!on || steps == 0) {
      return;
    }
    const double n = static_cast<double>(steps);
    std::fprintf(stderr,
                 "[DsparkProf] steps=%llu drafts=%llu layers_ms=%.1f "
                 "unembed_ms=%.1f markov_ms=%.1f d2h_ms=%.1f layers_per=%.2f "
                 "unembed_per=%.2f markov_per=%.2f d2h_per=%.2f fwd_per=%.2f "
                 "selgemm_per=%.2f select_per=%.2f\n",
                 static_cast<unsigned long long>(steps),
                 static_cast<unsigned long long>(drafts), layers_ms, unembed_ms,
                 markov_ms, d2h_ms, layers_ms / n, unembed_ms / n,
                 markov_ms / n, d2h_ms / n, (layers_ms + unembed_ms) / n,
                 selgemm_ms / n, select_ms / n);
    std::fflush(stderr);
  }

  void Record(std::uint32_t draft_count) {
    if (!on) {
      return;
    }
    float layers = 0.0F;
    float unembed = 0.0F;
    float markov = 0.0F;
    float d2h = 0.0F;
    float selgemm = 0.0F;
    float select = 0.0F;
    HIP_CHECK(hipEventElapsedTime(&layers, ev[0], ev[1]));
    HIP_CHECK(hipEventElapsedTime(&unembed, ev[1], ev[2]));
    HIP_CHECK(hipEventElapsedTime(&markov, ev[2], ev[3]));
    HIP_CHECK(hipEventElapsedTime(&d2h, ev[3], ev[4]));
    HIP_CHECK(hipEventElapsedTime(&selgemm, ev[2], ev[5]));
    HIP_CHECK(hipEventElapsedTime(&select, ev[5], ev[3]));
    layers_ms += static_cast<double>(layers);
    unembed_ms += static_cast<double>(unembed);
    markov_ms += static_cast<double>(markov);
    d2h_ms += static_cast<double>(d2h);
    selgemm_ms += static_cast<double>(selgemm);
    select_ms += static_cast<double>(select);
    ++steps;
    drafts += draft_count;
    std::fprintf(stderr,
                 "[DsparkProfStep] n=%llu d=%u layers=%.3f unembed=%.3f "
                 "markov=%.3f d2h=%.3f selgemm=%.3f select=%.3f\n",
                 static_cast<unsigned long long>(steps), draft_count, layers,
                 unembed, markov, d2h, selgemm, select);
    std::fflush(stderr);
    if ((steps % 16U) == 0U) {
      Dump();
      std::fflush(stderr);
    }
  }
};

DsparkStepProf g_dspark_prof;

void DsparkProfAtexit() {
  g_dspark_prof.Dump();
}

template<typename T>
  requires(std::is_unsigned_v<T>)
void PutLittleEndian(std::span<std::uint8_t> destination, std::size_t offset,
                     T value) {
  if (offset > destination.size() || sizeof(T) > destination.size() - offset) {
    throw std::length_error("DFlash GPU persistent header is truncated");
  }
  for (std::size_t byte = 0; byte < sizeof(T); ++byte) {
    destination[offset + byte] =
        static_cast<std::uint8_t>(value >> (byte * 8U));
  }
}

template<typename T>
  requires(std::is_unsigned_v<T>)
[[nodiscard]] T GetLittleEndian(std::span<const std::uint8_t> source,
                                std::size_t offset) {
  if (offset > source.size() || sizeof(T) > source.size() - offset) {
    throw std::invalid_argument("DFlash GPU persistent header is truncated");
  }
  T value = 0;
  for (std::size_t byte = 0; byte < sizeof(T); ++byte) {
    value |= static_cast<T>(source[offset + byte]) << (byte * 8U);
  }
  return value;
}

[[nodiscard]] std::size_t CheckedPersistentAdd(std::size_t left,
                                               std::size_t right) {
  if (right > std::numeric_limits<std::size_t>::max() - left) {
    throw std::overflow_error("DFlash GPU persistent size overflows");
  }
  return left + right;
}

[[nodiscard]] std::size_t PersistentSizeFromU64(std::uint64_t value) {
  if (value > std::numeric_limits<std::size_t>::max()) {
    throw std::overflow_error("DFlash GPU persistent size overflows");
  }
  return static_cast<std::size_t>(value);
}

template<typename T>
void AllocateBuffer(T*& pointer, std::size_t elements) {
  pointer = static_cast<T*>(detail::AllocateDevice(elements * sizeof(T)));
}

/// Widest proposal block; BF16 context injection also uses sixteen rows.
constexpr std::size_t kDFlashMaxSharedBatch = 8;
// The rows of a block of 16 tokens. The small-batch route of quantized weights
// reads each weight row once or twice for them; the prompt's route beyond it
// works on tiles of 64 rows, whatever their number.
constexpr std::size_t kDFlashMaxBlockRows = 16;

/// Prompt-sized injection blocks switch from the 8/16-row weight-sharing loop
/// to one batched launch per projection.
constexpr std::size_t kDFlashBatchedInjectRows = 64;

void NormalizeAndRotateQK(float* query, float* key, const float* query_weight,
                          const float* key_weight,
                          const core::ModelConfig& config,
                          std::uint32_t query_heads, std::size_t rows,
                          std::uint32_t position, hipStream_t stream) {
  // The target's fused kernel has the same reduction and RoPE arithmetic.
  // DFlash2 keeps its own ring cache, so only the in-place Q/K outputs are
  // used.
  if (config.head_dim <= 256) {
    LaunchBatchedFusedQKNormRoPEKvWrite(
        query, key, key, query_weight, key_weight, query, key, nullptr, nullptr,
        nullptr, nullptr, 0, position, rows, 0, query_heads,
        config.num_key_value_heads, config.head_dim, config.rotary_dim,
        config.rope_theta, config.norm_eps_pre, stream);
    return;
  }
  if (query_heads != 0) {
    LaunchBatchedPerHeadRMSNorm(query, query_weight, query, rows, query_heads,
                                config.head_dim, config.norm_eps_pre, stream);
  }
  LaunchBatchedPerHeadRMSNorm(key, key_weight, key, rows,
                              config.num_key_value_heads, config.head_dim,
                              config.norm_eps_pre, stream);
  LaunchBatchedRoPE(query, key, rows, query_heads, config.num_key_value_heads,
                    config.head_dim, config.rotary_dim, position,
                    config.rope_theta, stream);
}

void TraceTensor(const DFlashTrace& trace, std::string_view name,
                 const float* device, std::size_t count, hipStream_t stream) {
  if (!trace)
    return;
  std::vector<float> host(count);
  HIP_CHECK(hipMemcpyAsync(host.data(), device, count * sizeof(float),
                           hipMemcpyDeviceToHost, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  trace(name, host);
}

}  // namespace

bool QwenDflashFfnDownInt8Eligible(core::GgmlType type, std::size_t batch,
                                   std::size_t k) noexcept {
  // The prefill reads_q8_act gate (Q8_0 or a natively decoded K-quant
  // weight) plus the draft-width and tiled-Q8_1 shape limits.
  const bool weight_ok =
      type == core::GgmlType::kQ8_0 || detail::IsNativeWmmaQuant(type);
  return weight_ok && batch <= kDFlashMaxSharedBatch && batch != 0 && k != 0 &&
         k % 32U == 0U;
}

QwenDFlashGpuSnapshot::~QwenDFlashGpuSnapshot() {
  if (ready_ != nullptr) {
    (void)hipEventSynchronize(ready_);
    (void)hipEventDestroy(ready_);
  }
  if (d_k_ != nullptr) {
    (void)hipFree(d_k_);
  }
  if (d_v_ != nullptr) {
    (void)hipFree(d_v_);
  }
}

std::size_t QwenDFlashGpuSnapshot::PersistentPayloadBytes() const {
  return CheckedPersistentAdd(kDFlashGpuPersistentHeaderBytes, payload_bytes_);
}

std::size_t QwenDFlashGpuSnapshot::SerializePersistent(
    std::span<std::uint8_t> destination) const {
  const std::size_t expected_bytes = PersistentPayloadBytes();
  if (destination.size() != expected_bytes) {
    throw std::invalid_argument(
        "DFlash GPU persistent destination size is invalid");
  }
  if (history_capacity_ == 0 || history_capacity_ > max_context_ ||
      valid_context_ > max_context_ ||
      (kv_width_ != 0 &&
       valid_context_ > std::numeric_limits<std::size_t>::max() / kv_width_) ||
      elements_per_layer_ != static_cast<std::size_t>(
                                 std::min(valid_context_, history_capacity_)) *
                                 kv_width_ ||
      (elements_per_layer_ != 0 &&
       num_layers_ >
           std::numeric_limits<std::size_t>::max() / elements_per_layer_)) {
    throw std::invalid_argument("DFlash GPU snapshot metadata is malformed");
  }
  const std::size_t total_elements =
      static_cast<std::size_t>(num_layers_) * elements_per_layer_;
  if (total_elements >
      std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    throw std::overflow_error("DFlash GPU persistent size overflows");
  }
  const std::size_t bytes_per_kind = total_elements * sizeof(float);
  if (bytes_per_kind >
          std::numeric_limits<std::size_t>::max() - bytes_per_kind ||
      payload_bytes_ != bytes_per_kind + bytes_per_kind ||
      (bytes_per_kind != 0 && (d_k_ == nullptr || d_v_ == nullptr))) {
    throw std::invalid_argument("DFlash GPU snapshot payload is malformed");
  }

  // K/V copies overwrite the payload; do not clear those pages on the CPU.
  std::fill_n(destination.begin(), kDFlashGpuPersistentHeaderBytes,
              std::uint8_t{0});
  std::copy(kDFlashGpuPersistentMagic.begin(), kDFlashGpuPersistentMagic.end(),
            destination.begin());
  PutLittleEndian<std::uint32_t>(destination, 8, kDFlashGpuPersistentVersion);
  PutLittleEndian<std::uint32_t>(
      destination, 12,
      static_cast<std::uint32_t>(kDFlashGpuPersistentHeaderBytes));
  PutLittleEndian<std::uint32_t>(destination, 16, num_layers_);
  PutLittleEndian<std::uint32_t>(destination, 20, kv_width_);
  PutLittleEndian<std::uint32_t>(destination, 24, max_context_);
  PutLittleEndian<std::uint32_t>(destination, 28, valid_context_);
  PutLittleEndian<std::uint64_t>(
      destination, 32, static_cast<std::uint64_t>(elements_per_layer_));
  PutLittleEndian<std::uint64_t>(destination, 40,
                                 static_cast<std::uint64_t>(payload_bytes_));
  PutLittleEndian<std::uint64_t>(destination, 48,
                                 static_cast<std::uint64_t>(expected_bytes));

  PutLittleEndian<std::uint64_t>(destination, 56, history_capacity_);

  if (bytes_per_kind != 0) {
    if (ready_ != nullptr && hipEventSynchronize(ready_) != hipSuccess) {
      throw std::runtime_error("DFlash GPU snapshot copy failed");
    }
    SnapshotTransfer transfer;
    transfer.Copy(destination.data() + kDFlashGpuPersistentHeaderBytes, d_k_,
                  bytes_per_kind);
    transfer.Copy(
        destination.data() + kDFlashGpuPersistentHeaderBytes + bytes_per_kind,
        d_v_, bytes_per_kind);
  }
  return destination.size();
}

QwenDFlashGpuExecutor::QwenDFlashGpuExecutor(
    std::shared_ptr<const QwenDFlashGpuModel> model, std::uint32_t max_context)
    : model_(std::move(model)), max_context_(max_context) {
  try {
    Allocate();
    Reset();
  } catch (...) {
    Free();
    throw;
  }
}

QwenDFlashGpuExecutor::~QwenDFlashGpuExecutor() {
  if (stream_ != nullptr) {
    (void)hipStreamSynchronize(stream_);
  }
  Free();
}

// The drafter's unembed and the DSpark markov scan are both
// linear in the drafter vocab, and the target verifies every drafted token,
// so greedy blocks may draft over the frequent head rows
// [0, H) plus the special-token tail [T, V) only. Mirrors the MTP trim
// (mtp/executor.cpp ConfigureDraftVocab) on the DFlash weights; the tail
// keeps every special token the passed list knows about.
void QwenDFlashGpuExecutor::ConfigureDraftVocab(
    const std::vector<std::uint32_t>& special_ids) {
  draft_head_rows_ = 0;
  draft_tail_start_ = 0;
  draft_rows_ = 0;
  draft_row_bytes_ = 0;
  const auto& weights = model_->GetWeights();
  const auto& df_cfg = model_->GetDFlashConfig();
  const std::size_t vocab = weights.config.vocab_size;
  const std::size_t hidden = weights.config.hidden_size;
  const char* reason = nullptr;
  long requested = 98304L;
  const char* env = ::superroc::core::GetEnv("SUPERROC_DFLASH_DRAFT_VOCAB");
  const bool env_set = env != nullptr && env[0] != '\0';
  // The default head was measured on the Qwen3.5 BPE vocabulary (frequent
  // tokens at low ids): 248,320 rows on the Qwen3.5 export, 248,144 on the
  // MiniCPM-V-4.7 drafter. Any other vocab trims only when
  // SUPERROC_DFLASH_DRAFT_VOCAB asks for it.
  constexpr std::array<std::size_t, 2> kDefaultTrimVocabs{248320, 248144};
  bool default_measured = false;
  for (const std::size_t measured : kDefaultTrimVocabs) {
    default_measured = default_measured || vocab == measured;
  }
  if (!env_set && !default_measured) {
    reason =
        "the default trim is measured on the Qwen3.5-family vocab "
        "(248320 or 248144 rows) only";
  } else if (env_set) {
    char* parsed_end = nullptr;
    requested = std::strtol(env, &parsed_end, 10);
    if (parsed_end == env || *parsed_end != '\0') {
      reason = "SUPERROC_DFLASH_DRAFT_VOCAB is not a whole number";
    }
  }
  std::size_t head = 0;
  std::size_t tail = vocab;
  if (reason == nullptr &&
      (requested <= 0 || static_cast<std::size_t>(requested) >= vocab)) {
    reason = env_set ? "SUPERROC_DFLASH_DRAFT_VOCAB keeps the full head"
                     : "the default covers the whole vocab";
  }
  if (reason == nullptr) {
    const std::size_t row_bytes =
        superroc::quant::EncodedSizeBytes(weights.output.type, hidden);
    const char* refused = nullptr;
    if (requested < 1024) {
      refused = "below 1024 rows";
    } else if (row_bytes == 0 || weights.output.data == nullptr) {
      refused = "the LM head type has no row size here";
    } else if ((hidden % 256) != 0) {
      refused = "hidden size is not a multiple of 256";
    }
    if (refused != nullptr) {
      reason = refused;
    } else {
      // Rows in multiples of 256: a whole number of GEMV row groups and a
      // whole number of K/IQ super-blocks for every row size the encoder
      // knows, so a row prefix and a row tail stay valid matrices.
      head = (static_cast<std::size_t>(requested) + 255) / 256 * 256;
      tail = vocab;
      for (const std::uint32_t id : special_ids) {
        const std::size_t row = static_cast<std::size_t>(id);
        if (row >= head && row < vocab) {
          tail = std::min(tail, row / 256 * 256);
        }
      }
      if (tail < head) {
        tail = head;
      }
      if (head >= vocab || head + (vocab - tail) >= vocab) {
        reason = "the trim saves no rows";
      } else {
        draft_row_bytes_ = row_bytes;
      }
    }
  }
  if (reason != nullptr) {
    std::fprintf(stderr, "DFlash draft vocab: full head (%s)\n", reason);
    return;
  }
  draft_head_rows_ = static_cast<std::uint32_t>(head);
  draft_tail_start_ = static_cast<std::uint32_t>(tail);
  draft_rows_ = static_cast<std::uint32_t>(head + (vocab - tail));
  // Allocate() runs before the trim is known (the backend configures the
  // executor once it exists), so the tail scratch is sized here.
  if (d_logits_tail_ != nullptr) {
    (void)hipFree(d_logits_tail_);
    d_logits_tail_ = nullptr;
  }
  const std::size_t tail_columns = vocab - draft_tail_start_;
  const std::size_t tail_elements =
      static_cast<std::size_t>(df_cfg.block_size) * tail_columns;
  AllocateBuffer(d_logits_tail_, tail_elements);
  scratch_bytes_ += tail_elements * sizeof(float);
  std::fprintf(
      stderr,
      "DFlash draft vocab: rows [0, %zu) + [%zu, %zu) = %u of %zu "
      "(%.1f %%)\n",
      head, tail, vocab, draft_rows_, vocab,
      100.0 * static_cast<double>(draft_rows_) / static_cast<double>(vocab));
  // The rare-token table exists only for the opt-in fallback; with the
  // switch off nothing below runs and the trim is unchanged.
  if (DraftVocabFallbackEnabled()) {
    if (d_draft_rows_ != nullptr) {
      (void)hipFree(d_draft_rows_);
      d_draft_rows_ = nullptr;
    }
    if (d_draft_ids_ != nullptr) {
      (void)hipFree(d_draft_ids_);
      d_draft_ids_ = nullptr;
    }
    if (d_draft_logits_ != nullptr) {
      (void)hipFree(d_draft_logits_);
      d_draft_logits_ = nullptr;
    }
    AllocateBuffer(d_draft_rows_,
                   std::size_t{kDFlashDraftTableRows} * draft_row_bytes_);
    AllocateBuffer(d_draft_ids_, kDFlashDraftTableRows);
    AllocateBuffer(
        d_draft_logits_,
        static_cast<std::size_t>(df_cfg.block_size) * kDFlashDraftTableRows);
    scratch_bytes_ += std::size_t{kDFlashDraftTableRows} * draft_row_bytes_ +
                      kDFlashDraftTableRows * sizeof(std::int32_t) +
                      static_cast<std::size_t>(df_cfg.block_size) *
                          kDFlashDraftTableRows * sizeof(float);
    ClearDraftRows(0);
  }
}

void QwenDFlashGpuExecutor::ClearDraftRows(std::uint32_t first) {
  if (d_draft_ids_ == nullptr || first > kDFlashDraftTableRows) {
    throw std::invalid_argument("invalid DFlash draft table clear");
  }
  // Stale gathered rows stay; an ID of -1 masks the slot in the scans.
  if (first != kDFlashDraftTableRows) {
    HIP_CHECK(hipMemsetAsync(
        d_draft_ids_ + first, 0xFF,
        (kDFlashDraftTableRows - first) * sizeof(std::int32_t), stream_));
  }
}

void QwenDFlashGpuExecutor::AppendDraftRows(std::uint32_t first,
                                            std::span<const std::int32_t> ids) {
  if (ids.empty()) {
    return;
  }
  const auto& weights = model_->GetWeights();
  const std::size_t vocab = weights.config.vocab_size;
  if (d_draft_ids_ == nullptr || first > kDFlashDraftTableRows ||
      ids.size() > kDFlashDraftTableRows - first || draft_row_bytes_ == 0 ||
      weights.output.data == nullptr) {
    throw std::invalid_argument("invalid DFlash draft table append");
  }
  for (const std::int32_t id : ids) {
    if (id < 0 || static_cast<std::size_t>(id) >= vocab) {
      throw std::invalid_argument("invalid DFlash draft table append");
    }
  }
  // The upload source lives until the next append; every draft
  // synchronizes this stream before then.
  draft_upload_.assign(ids.begin(), ids.end());
  HIP_CHECK(hipMemcpyAsync(d_draft_ids_ + first, draft_upload_.data(),
                           draft_upload_.size() * sizeof(std::int32_t),
                           hipMemcpyHostToDevice, stream_));
  // Appends carry only newly tabled tokens (the first catch-up is bounded
  // by the table size), so gathering with device copies on the draft
  // stream needs no new kernel.
  const auto* head_rows = static_cast<const std::uint8_t*>(weights.output.data);
  for (std::size_t index = 0; index < ids.size(); ++index) {
    HIP_CHECK(hipMemcpyAsync(
        d_draft_rows_ +
            (static_cast<std::size_t>(first) + index) * draft_row_bytes_,
        head_rows + static_cast<std::size_t>(ids[index]) * draft_row_bytes_,
        draft_row_bytes_, hipMemcpyDeviceToDevice, stream_));
  }
}

std::unique_ptr<QwenDFlashGpuExecutor> QwenDFlashGpuExecutor::Create(
    std::shared_ptr<const QwenDFlashGpuModel> model, std::uint32_t max_context,
    std::string* error_msg) {
  if (model == nullptr || max_context == 0 ||
      max_context > model->GetConfig().context_length) {
    if (error_msg != nullptr) {
      *error_msg = "DFlash GPU executor context is invalid";
    }
    return nullptr;
  }
  try {
    return std::unique_ptr<QwenDFlashGpuExecutor>(
        new QwenDFlashGpuExecutor(std::move(model), max_context));
  } catch (const std::exception& exception) {
    if (error_msg != nullptr) {
      *error_msg = exception.what();
    }
    return nullptr;
  }
}

namespace {

/// A block of more than eight rows reads a 4-bit output head once through the
/// target's check kernel, whose working rows belong to a stream. A drafter
/// without a set of its own is refused at every block (one line in the log,
/// SUPERROC_FP4_SLOT_REFUSE) and reads the whole head twice.
void AttachHeadRows(const core::ModelConfig& config,
                    const models::QwenTensorRef& head, std::size_t block_size,
                    hipStream_t stream) {
  if (!IsDenseFp5(head.type) &&
      (block_size <= kDFlashMaxSharedBatch ||
       (head.type != core::GgmlType::kQ4_0_ROCMFP4 &&
        head.type != core::GgmlType::kQ4_0_ROCMFP4_FAST))) {
    return;
  }
  const std::size_t width =
      (static_cast<std::size_t>(config.hidden_size) + 31) / 32 * 32;
  (void)superroc_fp4_slot_stream_attach_grow(stream, __func__,
                                             static_cast<long>(width));
  (void)WarmupRocmFp4Slots(std::max(width, RocmFp4WarmedK()), stream);
}

}  // namespace

void QwenDFlashGpuExecutor::Allocate() {
  const auto& cfg = model_->GetConfig();
  const auto& df_cfg = model_->GetDFlashConfig();
  const std::size_t hidden_size = cfg.hidden_size;
  const std::size_t intermediate_size = cfg.intermediate_size;
  const std::size_t kv_dim =
      static_cast<std::size_t>(cfg.num_key_value_heads) * cfg.head_dim;
  const std::size_t q_dim = cfg.AttentionSize();
  const std::size_t block_size = df_cfg.block_size;
  const std::size_t num_layers = df_cfg.num_layers;
  const std::size_t enc_in_dim = df_cfg.EncoderInputWidth(hidden_size);
  const std::size_t dynamic_size =
      std::max<std::size_t>(1, df_cfg.DynamicCoefficientCount(hidden_size));

  const auto error = hipStreamCreate(&stream_);
  if (error != hipSuccess) {
    throw std::runtime_error("DFlash hipStreamCreate failed");
  }
  AttachHeadRows(cfg, model_->GetWeights().output, block_size, stream_);
  // Batched context injection uses the BLAS BF16 GEMM for the projections no
  // exact grouped launcher covers, even when decode blocks stay within the
  // shared-batch width.
  HIPBLAS_CHECK(hipblasCreate(&hipblas_handle_));
  HIPBLAS_CHECK(hipblasSetStream(hipblas_handle_, stream_));
  hipblaslt_gemm_ = std::make_unique<HipblasLtGemm>();

  // Attention only reads the sliding window. Preserve FP32 values and global
  // RoPE positions, but reuse physical slots as history advances.
  history_capacity_ = std::min(max_context_, df_cfg.sliding_window == 0
                                                 ? max_context_
                                                 : df_cfg.sliding_window);
  injection_capacity_ = std::min(max_context_, std::uint32_t{256});
  // Allocate KV caches per layer
  d_injected_k_.resize(num_layers, nullptr);
  d_injected_v_.resize(num_layers, nullptr);
  for (std::size_t i = 0; i < num_layers; ++i) {
    AllocateBuffer(d_injected_k_[i], history_capacity_ * kv_dim);
    AllocateBuffer(d_injected_v_[i], history_capacity_ * kv_dim);
  }

  const auto allocate_scratch = [this](auto*& pointer, std::size_t elements) {
    AllocateBuffer(pointer, elements);
    scratch_bytes_ += elements * sizeof(*pointer);
  };
  // Scratch buffers for prompt injection & block drafting
  allocate_scratch(d_target_features_, injection_capacity_ * enc_in_dim);
  allocate_scratch(
      d_fused_features_,
      std::max<std::size_t>(injection_capacity_, block_size) * hidden_size);
  allocate_scratch(
      d_block_normed_,
      std::max<std::size_t>(injection_capacity_, block_size) * hidden_size);
  allocate_scratch(
      d_k_block_,
      std::max<std::size_t>(injection_capacity_, block_size) * kv_dim);
  allocate_scratch(
      d_v_block_,
      std::max<std::size_t>(injection_capacity_, block_size) * kv_dim);

  // Scratch buffers for block drafting (size = block_size)
  allocate_scratch(d_block_hidden_, block_size * hidden_size);
  allocate_scratch(d_conv_hidden_, block_size * hidden_size);
  allocate_scratch(d_dynamic_coefficients_, block_size * dynamic_size);
  allocate_scratch(d_q_, block_size * q_dim);
  allocate_scratch(d_attn_out_, block_size * q_dim);
  attn_split_elements_ = kernels::DFlashAttentionSplitScratchElements(
      static_cast<std::uint32_t>(block_size), cfg.num_attention_heads,
      cfg.head_dim);
  allocate_scratch(d_attn_split_, attn_split_elements_);
  const auto selector_scratch_elements =
      kernels::DFlashSelectorScratchElements(cfg.vocab_size);
  const auto ffn_scratch_width =
      std::max(intermediate_size, selector_scratch_elements);
  allocate_scratch(d_ffn_gate_, block_size * ffn_scratch_width);
  allocate_scratch(d_ffn_up_, block_size * ffn_scratch_width);
  allocate_scratch(d_ffn_down_, block_size * hidden_size);
  allocate_scratch(d_logits_, block_size * cfg.vocab_size);
  allocate_scratch(
      d_selector_hidden_,
      block_size * std::max<std::uint32_t>(df_cfg.selector_rank, 1));
  allocate_scratch(
      d_selector_candidate_ids_,
      block_size * std::max<std::uint32_t>(df_cfg.selector_top_k, 1));
  allocate_scratch(
      d_selector_candidate_probabilities_,
      block_size * std::max<std::uint32_t>(df_cfg.selector_top_k, 1));
  allocate_scratch(d_selector_uniforms_,
                   block_size + (cfg.vocab_size == 248320 ? 7760 : 0));
  // Top-1 probability gate scratch (SUPERROC_DFLASH_P_MIN): one (max,
  // sum-of-exp) pair per (proposal row, scanned vocabulary block). Sized for
  // the untrimmed scan plus one block; the greedy vocabulary trim only removes
  // rows. The untrimmed scan is the larger of the two routes in practice.
  const std::size_t selector_lse_elements =
      block_size *
      (static_cast<std::size_t>(
           kernels::DFlashSelectorPartialBlocks(cfg.vocab_size, 0U, 0U)) +
       1U);
  allocate_scratch(d_selector_lse_max_, selector_lse_elements);
  allocate_scratch(d_selector_lse_sum_, selector_lse_elements);
  q2_act_scratch_bytes_ = kernels::DFlashQ2KWmmaScratchBytes(
      static_cast<std::uint32_t>(hidden_size));
  allocate_scratch(d_q2_act_scratch_, q2_act_scratch_bytes_);
  radix_scratch_bytes_ = kernels::DFlashSelectorRadixScratchBytes(
      static_cast<std::uint32_t>(block_size));
  allocate_scratch(d_radix_scratch_, radix_scratch_bytes_);
  // One extra slot so a draft id at index block_size does not alias
  // the first confidence.
  allocate_scratch(d_out_token_, 2 * block_size + 1);
  d_confidences_ = reinterpret_cast<float*>(d_out_token_ + block_size + 1);
  HIP_CHECK(
      hipHostMalloc(reinterpret_cast<void**>(&h_block_io_),
                    (3 * block_size + (cfg.vocab_size == 248320 ? 7760 : 0)) *
                        sizeof(std::uint32_t),
                    0));
  // Device position for the captured pass and its coherent readback.
  // A mapped allocation the driver cannot alias simply leaves both
  // Part C routes off; the launched route never touches them.
  allocate_scratch(d_current_pos_, 1);
  {
    const std::size_t publish_units =
        2 * block_size +
        2 * block_size * std::max<std::uint32_t>(df_cfg.selector_top_k, 1U);
    void* host = nullptr;
    if (hipHostMalloc(&host, publish_units * sizeof(std::uint32_t),
                      hipHostMallocMapped | hipHostMallocCoherent) ==
            hipSuccess &&
        host != nullptr) {
      void* device = nullptr;
      if (hipHostGetDevicePointer(&device, host, 0) == hipSuccess &&
          device != nullptr) {
        h_publish_ = static_cast<std::uint32_t*>(host);
        d_publish_ = static_cast<std::uint32_t*>(device);
      } else {
        (void)hipHostFree(host);
      }
    }
  }
  // BF16 conversion scratch: large decode blocks round-trip FFN activations,
  // batched context injection converts whole prompt-sized feature blocks.
  allocate_scratch(d_bf16_input_,
                   std::max<std::size_t>(injection_capacity_ * enc_in_dim,
                                         block_size * intermediate_size));

  PrewarmBlockGemms();
}

void QwenDFlashGpuExecutor::PrewarmBlockGemms() {
  if (hipblaslt_gemm_ == nullptr) {
    return;
  }

  const auto& weights = model_->GetWeights();
  const auto& cfg = model_->GetConfig();
  const auto& df_cfg = model_->GetDFlashConfig();
  if (weights.layers.empty() || df_cfg.block_size < 2) {
    return;
  }

  const auto& layer = weights.layers.front();
  const std::size_t hidden_size = cfg.hidden_size;
  const std::size_t intermediate_size = cfg.intermediate_size;
  const std::size_t q_dim = cfg.AttentionSize();
  const std::size_t kv_dim =
      static_cast<std::size_t>(cfg.num_key_value_heads) * cfg.head_dim;
  const std::size_t dynamic_size = df_cfg.DynamicCoefficientCount(hidden_size);

  HIP_CHECK(hipMemsetAsync(d_block_normed_, 0,
                           df_cfg.block_size * hidden_size * sizeof(float),
                           stream_));
  HIP_CHECK(hipMemsetAsync(d_conv_hidden_, 0,
                           df_cfg.block_size * hidden_size * sizeof(float),
                           stream_));
  HIP_CHECK(hipMemsetAsync(d_attn_out_, 0,
                           df_cfg.block_size * q_dim * sizeof(float), stream_));
  HIP_CHECK(hipMemsetAsync(
      d_ffn_gate_, 0, df_cfg.block_size * intermediate_size * sizeof(float),
      stream_));

  const auto prewarm = [&](const models::QwenTensorRef& weight,
                           const float* input, float* output,
                           std::size_t batch_size, std::size_t output_size,
                           std::size_t input_size) {
    if (weight.type == core::GgmlType::kBF16 &&
        batch_size > kDFlashMaxSharedBatch) {
      RunBlockGemm(weight, input, output, batch_size, output_size, input_size);
    }
  };

  for (std::size_t block_count = 2; block_count <= df_cfg.block_size;
       ++block_count) {
    if (df_cfg.has_dynamic_conv) {
      prewarm(layer.attention_conv_projection, d_block_normed_,
              d_dynamic_coefficients_, block_count, dynamic_size, hidden_size);
    }
    prewarm(layer.transformer.attn_q, d_conv_hidden_, d_q_, block_count, q_dim,
            hidden_size);
    prewarm(layer.transformer.attn_k, d_conv_hidden_, d_k_block_, block_count,
            kv_dim, hidden_size);
    prewarm(layer.transformer.attn_output, d_attn_out_, d_fused_features_,
            block_count, hidden_size, q_dim);
    prewarm(layer.transformer.ffn_gate, d_conv_hidden_, d_ffn_gate_,
            block_count, intermediate_size, hidden_size);
    prewarm(layer.transformer.ffn_down, d_ffn_gate_, d_ffn_down_, block_count,
            hidden_size, intermediate_size);
  }

  for (std::size_t draft_count = 1; draft_count < df_cfg.block_size;
       ++draft_count) {
    if (df_cfg.has_selector) {
      prewarm(weights.selector_hidden, d_block_normed_, d_selector_hidden_,
              draft_count, df_cfg.selector_rank, hidden_size);
    }
    prewarm(weights.output, d_block_normed_, d_logits_, draft_count,
            cfg.vocab_size, hidden_size);
  }

  HIP_CHECK(hipStreamSynchronize(stream_));
}

void QwenDFlashGpuExecutor::RunBlockGemm(const models::QwenTensorRef& weight,
                                         const float* input, float* output,
                                         std::size_t batch_size,
                                         std::size_t output_size,
                                         std::size_t input_size) {
  if (BenchSkipDflashGemm()) {
    return;
  }
  if (IsDenseFp5(weight.type)) {
    if (output_size != 0) {
      DenseFp5Rows(weight.data, input, output, batch_size, output_size,
                   input_size, stream_, "draft output");
    }
    return;
  }
  // opt-q4kxl: the Q4_K_M DFlash-2 companion keeps its K-quant weights packed
  // (PackBlockMatrix), so they must take a quant-aware route. The dense
  // LaunchBatchedGEMM below reads its operand as F32 or BF16 and would walk far
  // past the end of a 0.56 byte-per-element Q4_K row.
  if (weight.type == core::GgmlType::kQ8_0 ||
      detail::IsNativeWmmaQuant(weight.type)) {
    // The FP32-activation route streams each quantized weight row once for the
    // whole block and needs no BF16 activation round trip. It also beat the
    // matrix-core W8A8 route once the shared kernel read activations as float4
    // (11.3 vs 12.2 ms per draft block), so there is one route here.
    // An output head in the 4-bit format of the target: the target's own check
    // kernel reads it once for up to 16 rows.
    if (batch_size > kDFlashMaxSharedBatch &&
        batch_size <= kDFlashMaxBlockRows &&
        (weight.type == core::GgmlType::kQ4_0_ROCMFP4 ||
         weight.type == core::GgmlType::kQ4_0_ROCMFP4_FAST) &&
        superroc_fp4_gemv_verify_m(
            RocmFp4Qtype(weight.type), weight.data, input, output,
            static_cast<int>(input_size), static_cast<int>(output_size),
            static_cast<int>(batch_size), stream_) == SUPERROC_FP4_OK)
      return;
    if (batch_size <= kDFlashMaxBlockRows) {
      LaunchBatchedQuantGEMMFp32(weight.type, weight.data, input, output,
                                 batch_size, output_size, input_size, stream_);
      return;
    }
    LaunchFloatToBfloat16(input, d_bf16_input_, batch_size * input_size,
                          stream_);
    LaunchBatchedQuantGEMMBf16(weight.type, weight.data, d_bf16_input_, output,
                               batch_size, output_size, input_size, stream_);
    return;
  }

  if (weight.type != core::GgmlType::kBF16) {
    LaunchBatchedGEMM(weight.data, weight.type == core::GgmlType::kBF16, input,
                      output, batch_size, output_size, input_size, stream_);
    return;
  }

  if (batch_size <= kDFlashMaxSharedBatch) {
    LaunchExactBf16GEMMFp32SmallBatch(weight.data, input, output, batch_size,
                                      output_size, input_size, stream_);
    return;
  }

  LaunchFloatToBfloat16(input, d_bf16_input_, batch_size * input_size, stream_);
  if (hipblaslt_gemm_ != nullptr &&
      hipblaslt_gemm_->RunBf16(weight.data, d_bf16_input_, output, batch_size,
                               output_size, input_size, stream_)) {
    return;
  }
  LaunchHipblasGEMMBF16(hipblas_handle_, weight.data, d_bf16_input_, output,
                        batch_size, output_size, input_size, stream_);
}

void QwenDFlashGpuExecutor::RunInjectGemm(const models::QwenTensorRef& weight,
                                          const float* input, float* output,
                                          std::size_t num_tokens,
                                          std::size_t output_size,
                                          std::size_t input_size,
                                          bool allow_batched) {
  if (weight.data == nullptr || num_tokens == 0) {
    return;
  }
  // Share weight reads across tokens without rounding the FP32 features.
  // Sixteen rows amortize the large BF16 feature projection best; quantized
  // projections and tails use the existing kernels for up to eight rows.
  const bool is_bf16 = weight.type == core::GgmlType::kBF16;
  const bool is_packed_quant = weight.type == core::GgmlType::kQ8_0 ||
                               detail::IsNativeWmmaQuant(weight.type);
  if (!is_bf16 && !is_packed_quant) {
    LaunchBatchedGEMM(weight.data, is_bf16, input, output, num_tokens,
                      output_size, input_size, stream_);
    return;
  }

  // One batched launch per projection for prompt-sized blocks: every 8/16-row
  // launch re-reads the whole weight matrix, which dominates prefill once a
  // block spans hundreds of rows. Only the single-request injection path may
  // take this: the shared multi-request projection must stay numerically
  // identical to injecting each request alone. Decode keeps the small-row
  // paths below.
  if (allow_batched && num_tokens >= kDFlashBatchedInjectRows) {
    if (is_bf16) {
      // These are the shapes the prefill BF16 route groups into one exact
      // FP32-activation launch (TryLaunchBf16SmallBatchWave64); other shapes
      // would fall back inside that launcher to the 16-row loop, so route
      // them through the batched BF16 GEMM with a converted activation
      // buffer instead.
      const bool grouped_exact =
          (input_size == 5120 &&
           (output_size == 1024 || output_size == 12288 ||
            output_size == 17408 || output_size == 248320)) ||
          (output_size == 5120 && input_size == 6144);
      if (grouped_exact) {
        LaunchExactBf16GEMMFp32SmallBatch(weight.data, input, output,
                                          num_tokens, output_size, input_size,
                                          stream_);
        return;
      }
      LaunchFloatToBfloat16(input, d_bf16_input_, num_tokens * input_size,
                            stream_);
      if (hipblaslt_gemm_ != nullptr &&
          hipblaslt_gemm_->RunBf16(weight.data, d_bf16_input_, output,
                                   num_tokens, output_size, input_size,
                                   stream_)) {
        return;
      }
      LaunchHipblasGEMMBF16(hipblas_handle_, weight.data, d_bf16_input_, output,
                            num_tokens, output_size, input_size, stream_);
      return;
    }
    if (weight.type == core::GgmlType::kQ8_0) {
      // No FP32-activation launcher shares Q8_0 weight reads across a whole
      // block for these shapes; convert the block's activations to BF16 and
      // use the target prefill's quant route.
      LaunchFloatToBfloat16(input, d_bf16_input_, num_tokens * input_size,
                            stream_);
      LaunchBatchedQuantGEMM(weight.type, weight.data, d_bf16_input_, output,
                             num_tokens, output_size, input_size, stream_);
      return;
    }
    // Other packed quants keep the shared 8-row loop below.
  }

  for (std::size_t offset = 0; offset < num_tokens;) {
    const std::size_t chunk =
        is_bf16 && num_tokens - offset >= 16
            ? 16
            : std::min(kDFlashMaxSharedBatch, num_tokens - offset);
    const float* chunk_input = input + (offset * input_size);
    float* chunk_output = output + (offset * output_size);
    if (is_bf16) {
      LaunchExactBf16GEMMFp32SmallBatch(weight.data, chunk_input, chunk_output,
                                        chunk, output_size, input_size,
                                        stream_);
    } else {
      LaunchBatchedQuantGEMMFp32(weight.type, weight.data, chunk_input,
                                 chunk_output, chunk, output_size, input_size,
                                 stream_);
    }
    offset += chunk;
  }
}

void QwenDFlashGpuExecutor::Free() noexcept {
  for (auto& entry : draft_programs_) {
    if (entry.second.exec != nullptr) {
      (void)hipGraphExecDestroy(entry.second.exec);
    }
  }
  draft_programs_.clear();
  draft_program_failed_.clear();
  active_direct_.reset();
  draft_settle_ = 0;
  publish_enqueued_ = false;
  if (d_current_pos_ != nullptr) {
    (void)hipFree(d_current_pos_);
    d_current_pos_ = nullptr;
  }
  if (h_publish_ != nullptr) {
    (void)hipHostFree(h_publish_);
    h_publish_ = nullptr;
    d_publish_ = nullptr;
  }
  if (d_staged_ != nullptr) {
    (void)hipFree(d_staged_);
    d_staged_ = nullptr;
  }
  for (auto*& ptr : d_injected_k_) {
    if (ptr != nullptr) {
      (void)hipFree(ptr);
      ptr = nullptr;
    }
  }
  for (auto*& ptr : d_injected_v_) {
    if (ptr != nullptr) {
      (void)hipFree(ptr);
      ptr = nullptr;
    }
  }
  if (d_target_features_ != nullptr)
    (void)hipFree(d_target_features_);
  if (d_feature_stage_ != nullptr) {
    (void)hipFree(d_feature_stage_);
    d_feature_stage_ = nullptr;
  }
  {
    const std::lock_guard<std::mutex> fill_lock(spare_fill_mutex_);
    if (spare_fill_.valid()) {
      spare_fill_.wait();
    }
  }
  for (void** spare : {&spare_k_, &spare_v_}) {
    if (*spare != nullptr) {
      (void)hipFree(*spare);
      *spare = nullptr;
    }
  }
  if (stage_copied_ != nullptr) {
    (void)hipEventDestroy(stage_copied_);
    stage_copied_ = nullptr;
  }
  if (d_fused_features_ != nullptr)
    (void)hipFree(d_fused_features_);
  if (d_block_hidden_ != nullptr)
    (void)hipFree(d_block_hidden_);
  if (d_block_normed_ != nullptr)
    (void)hipFree(d_block_normed_);
  if (d_conv_hidden_ != nullptr)
    (void)hipFree(d_conv_hidden_);
  if (d_dynamic_coefficients_ != nullptr) {
    (void)hipFree(d_dynamic_coefficients_);
  }
  if (d_q_ != nullptr)
    (void)hipFree(d_q_);
  if (d_k_block_ != nullptr)
    (void)hipFree(d_k_block_);
  if (d_v_block_ != nullptr)
    (void)hipFree(d_v_block_);
  if (d_attn_out_ != nullptr)
    (void)hipFree(d_attn_out_);
  if (d_attn_split_ != nullptr)
    (void)hipFree(d_attn_split_);
  if (d_ffn_gate_ != nullptr)
    (void)hipFree(d_ffn_gate_);
  if (d_ffn_up_ != nullptr)
    (void)hipFree(d_ffn_up_);
  if (d_ffn_down_ != nullptr)
    (void)hipFree(d_ffn_down_);
  if (d_logits_ != nullptr)
    (void)hipFree(d_logits_);
  if (d_logits_tail_ != nullptr)
    (void)hipFree(d_logits_tail_);
  if (d_draft_rows_ != nullptr)
    (void)hipFree(d_draft_rows_);
  if (d_draft_ids_ != nullptr)
    (void)hipFree(d_draft_ids_);
  if (d_draft_logits_ != nullptr)
    (void)hipFree(d_draft_logits_);
  if (d_selector_hidden_ != nullptr)
    (void)hipFree(d_selector_hidden_);
  if (d_selector_candidate_ids_ != nullptr) {
    (void)hipFree(d_selector_candidate_ids_);
  }
  if (d_selector_candidate_probabilities_ != nullptr) {
    (void)hipFree(d_selector_candidate_probabilities_);
  }
  if (d_selector_uniforms_ != nullptr) {
    (void)hipFree(d_selector_uniforms_);
  }
  d_confidences_ = nullptr;  // inside d_out_token_
  if (h_block_io_ != nullptr) {
    (void)hipHostFree(h_block_io_);
    h_block_io_ = nullptr;
  }
  if (d_selector_lse_max_ != nullptr)
    (void)hipFree(d_selector_lse_max_);
  if (d_selector_lse_sum_ != nullptr)
    (void)hipFree(d_selector_lse_sum_);
  if (d_q2_act_scratch_ != nullptr)
    (void)hipFree(d_q2_act_scratch_);
  if (d_radix_scratch_ != nullptr)
    (void)hipFree(d_radix_scratch_);
  if (d_out_token_ != nullptr)
    (void)hipFree(d_out_token_);
  if (d_bf16_input_ != nullptr)
    (void)hipFree(d_bf16_input_);
  if (d_batch_scratch_ != nullptr)
    (void)hipFree(d_batch_scratch_);
  hipblaslt_gemm_.reset();
  if (hipblas_handle_ != nullptr) {
    (void)hipblasDestroy(hipblas_handle_);
    hipblas_handle_ = nullptr;
  }
  if (stream_ != nullptr) {
    (void)superroc_fp4_slot_stream_detach(stream_);
    (void)hipStreamDestroy(stream_);
    stream_ = nullptr;
  }
}

std::size_t QwenDFlashGpuExecutor::StateBytes() const noexcept {
  const std::size_t kv_width =
      static_cast<std::size_t>(model_->GetConfig().num_key_value_heads) *
      model_->GetConfig().head_dim;
  return 2U * model_->GetDFlashConfig().num_layers * history_capacity_ *
         kv_width * sizeof(float);
}

QwenGpuMemoryUsage QwenDFlashGpuExecutor::GetMemoryUsage() const noexcept {
  return {StateBytes(), scratch_bytes_ + batch_scratch_bytes_};
}

QwenGpuMemoryUsage QwenDFlashGpuExecutor::EstimateMemoryUsage(
    const QwenDFlashGpuModel& model, std::uint32_t max_context,
    std::size_t max_batch_width) {
  if (max_context == 0 || max_context > model.GetConfig().context_length ||
      max_batch_width == 0 || max_batch_width > 8)
    throw std::invalid_argument("DFlash memory estimate has invalid limits");
  const auto& config = model.GetConfig();
  const auto& draft = model.GetDFlashConfig();
  const std::size_t hidden = config.hidden_size;
  const std::size_t kv =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t block = draft.block_size;
  const std::size_t injection = std::min(max_context, std::uint32_t{256});
  const std::size_t shared = std::max(injection, block);
  // Allocate() floors the dynamic-coefficient scratch at one element for
  // drafters without a dynamic convolution; mirror that here.
  const std::size_t dynamic =
      std::max<std::size_t>(1, draft.DynamicCoefficientCount(hidden));
  const auto ffn_scratch_width = std::max<std::size_t>(
      config.intermediate_size,
      kernels::DFlashSelectorScratchElements(config.vocab_size));
  const std::size_t scratch_elements =
      injection * draft.EncoderInputWidth(hidden) +
      shared * (2U * hidden + 2U * kv) +
      block * (3U * hidden + dynamic + 2U * config.AttentionSize() +
               2U * ffn_scratch_width + config.vocab_size +
               // Allocate() floors the selector scratch at one element.
               std::max<std::uint32_t>(draft.selector_rank, 1U) +
               2U * std::max<std::uint32_t>(draft.selector_top_k, 1U) + 3U) +
      kernels::DFlashAttentionSplitScratchElements(
          static_cast<std::uint32_t>(block), config.num_attention_heads,
          config.head_dim) +
      // The top-1 gate's (max, sum-of-exp) pairs per row and scanned block
      // (Allocate: d_selector_lse_max_, d_selector_lse_sum_).
      2U * block *
          (static_cast<std::size_t>(kernels::DFlashSelectorPartialBlocks(
               config.vocab_size, 0U, 0U)) +
           1U);
  QwenGpuMemoryUsage usage{
      .request_state_bytes =
          2U * draft.num_layers *
          static_cast<std::size_t>(std::min(
              max_context,
              draft.sliding_window == 0 ? max_context : draft.sliding_window)) *
          kv * sizeof(float),
      .temporary_scratch_bytes = scratch_elements * sizeof(float),
  };
  usage.temporary_scratch_bytes +=
      kernels::DFlashQ2KWmmaScratchBytes(static_cast<std::uint32_t>(hidden)) +
      kernels::DFlashSelectorRadixScratchBytes(
          static_cast<std::uint32_t>(block)) +
      (config.vocab_size == 248320 ? 7760U * sizeof(float) : 0U) +
      // The extra output token and the position word.
      2U * sizeof(std::uint32_t) +
      // The tail rows of a trimmed draft head are sized after Allocate(): at
      // most the whole vocabulary.
      block * config.vocab_size * sizeof(float);
  // The BF16 conversion scratch always exists: large decode blocks round-trip
  // FFN activations, batched context injection converts whole prompt-sized
  // feature blocks.
  usage.temporary_scratch_bytes +=
      std::max<std::size_t>(injection * draft.EncoderInputWidth(hidden),
                            block * config.intermediate_size) *
      sizeof(hip_bfloat16);
  if (max_batch_width > 1 && config.head_dim <= 256)
    usage.temporary_scratch_bytes += BatchScratchBytes(
        model, max_batch_width * std::min<std::size_t>(block, max_context));
  if (UsesAsyncInjection(model))
    usage.temporary_scratch_bytes += AsyncInjectionBytes(model, max_context);
  return usage;
}

bool QwenDFlashGpuExecutor::UsesAsyncInjection(
    const QwenDFlashGpuModel& model) noexcept {
  if (!model.HasTargetModel() || !model.GetTargetModel().GetConfig().flint)
    return false;
  const char* async = ::superroc::core::GetEnv("SUPERROC_FLINT_DRAFT_ASYNC");
  return async == nullptr || std::string_view(async) != "0";
}

std::size_t QwenDFlashGpuExecutor::AsyncInjectionBytes(
    const QwenDFlashGpuModel& model, std::uint32_t max_context) noexcept {
  const auto& config = model.GetConfig();
  const auto& draft = model.GetDFlashConfig();
  const std::size_t history =
      std::min(max_context,
               draft.sliding_window == 0 ? max_context : draft.sliding_window);
  const std::size_t injection = std::min(max_context, std::uint32_t{256});
  const std::size_t stage = (history + injection) *
                            draft.EncoderInputWidth(config.hidden_size) *
                            sizeof(float);
  const std::size_t spare = static_cast<std::size_t>(draft.num_layers) *
                            history * config.num_key_value_heads *
                            config.head_dim * sizeof(float);
  return stage + 2U * spare;
}

std::size_t QwenDFlashGpuExecutor::SnapshotPayloadBytes() const noexcept {
  return SnapshotPayloadBytesAt(injected_context_len_);
}

std::size_t QwenDFlashGpuExecutor::SnapshotPayloadBytesAt(
    std::uint32_t position) const noexcept {
  const std::size_t kv_width =
      static_cast<std::size_t>(model_->GetConfig().num_key_value_heads) *
      model_->GetConfig().head_dim;
  return 2U * model_->GetDFlashConfig().num_layers *
         std::min(position, history_capacity_) * kv_width * sizeof(float);
}

std::unique_ptr<QwenDFlashGpuSnapshot> QwenDFlashGpuExecutor::SaveSnapshot()
    const {
  const std::size_t kv_width =
      static_cast<std::size_t>(model_->GetConfig().num_key_value_heads) *
      model_->GetConfig().head_dim;
  const std::size_t elements_per_layer =
      static_cast<std::size_t>(
          std::min(injected_context_len_, history_capacity_)) *
      kv_width;
  const std::size_t total_elements =
      model_->GetDFlashConfig().num_layers * elements_per_layer;
  const std::size_t bytes = total_elements * sizeof(float);

  auto snapshot =
      std::unique_ptr<QwenDFlashGpuSnapshot>(new QwenDFlashGpuSnapshot());
  snapshot->elements_per_layer_ = elements_per_layer;
  snapshot->num_layers_ = model_->GetDFlashConfig().num_layers;
  snapshot->kv_width_ = static_cast<std::uint32_t>(kv_width);
  snapshot->max_context_ = max_context_;
  snapshot->valid_context_ = injected_context_len_;
  snapshot->history_capacity_ = history_capacity_;
  snapshot->payload_bytes_ = SnapshotPayloadBytes();

  if (bytes == 0) {
    return snapshot;
  }
  // Only a full-window snapshot takes the spare full-window pair, so the
  // payload size is the size of the buffers the snapshot holds.
  if (!(async_inject_ && bytes == spare_bytes_ &&
        TakeSpareSnapshotBuffers(&snapshot->d_k_, &snapshot->d_v_))) {
    HIP_CHECK(hipMalloc(&snapshot->d_k_, bytes));
    HIP_CHECK(hipMalloc(&snapshot->d_v_, bytes));
  }
  auto* snapshot_k = static_cast<float*>(snapshot->d_k_);
  auto* snapshot_v = static_cast<float*>(snapshot->d_v_);
  for (std::size_t layer = 0; layer < snapshot->num_layers_; ++layer) {
    HIP_CHECK(hipMemcpyAsync(
        snapshot_k + layer * elements_per_layer, d_injected_k_[layer],
        elements_per_layer * sizeof(float), hipMemcpyDeviceToDevice, stream_));
    HIP_CHECK(hipMemcpyAsync(
        snapshot_v + layer * elements_per_layer, d_injected_v_[layer],
        elements_per_layer * sizeof(float), hipMemcpyDeviceToDevice, stream_));
  }
  if (async_inject_) {
    HIP_CHECK(
        hipEventCreateWithFlags(&snapshot->ready_, hipEventDisableTiming));
    HIP_CHECK(hipEventRecord(snapshot->ready_, stream_));
    return snapshot;
  }
  HIP_CHECK(hipStreamSynchronize(stream_));
  return snapshot;
}

void QwenDFlashGpuExecutor::RestoreSnapshot(
    const QwenDFlashGpuSnapshot& snapshot) {
  skipped_history_.Forget();
  const std::size_t kv_width =
      static_cast<std::size_t>(model_->GetConfig().num_key_value_heads) *
      model_->GetConfig().head_dim;
  const std::size_t expected_elements_per_layer =
      static_cast<std::size_t>(
          std::min(snapshot.valid_context_, history_capacity_)) *
      kv_width;
  if (snapshot.num_layers_ != model_->GetDFlashConfig().num_layers ||
      snapshot.kv_width_ != kv_width || snapshot.max_context_ != max_context_ ||
      snapshot.valid_context_ > max_context_ ||
      snapshot.history_capacity_ != history_capacity_ ||
      snapshot.elements_per_layer_ != expected_elements_per_layer) {
    throw std::invalid_argument(
        "DFlash snapshot is incompatible with the executor");
  }
  const std::size_t bytes =
      snapshot.elements_per_layer_ * snapshot.num_layers_ * sizeof(float);
  if (bytes != 0 && (snapshot.d_k_ == nullptr || snapshot.d_v_ == nullptr)) {
    throw std::invalid_argument("DFlash snapshot payload is incomplete");
  }
  const auto* snapshot_k = static_cast<const float*>(snapshot.d_k_);
  const auto* snapshot_v = static_cast<const float*>(snapshot.d_v_);
  if (snapshot.ready_ != nullptr) {
    HIP_CHECK(hipStreamWaitEvent(stream_, snapshot.ready_, 0));
  }
  for (std::size_t layer = 0; layer < snapshot.num_layers_; ++layer) {
    if (snapshot.elements_per_layer_ == 0) {
      continue;
    }
    HIP_CHECK(hipMemcpyAsync(d_injected_k_[layer],
                             snapshot_k + layer * snapshot.elements_per_layer_,
                             snapshot.elements_per_layer_ * sizeof(float),
                             hipMemcpyDeviceToDevice, stream_));
    HIP_CHECK(hipMemcpyAsync(d_injected_v_[layer],
                             snapshot_v + layer * snapshot.elements_per_layer_,
                             snapshot.elements_per_layer_ * sizeof(float),
                             hipMemcpyDeviceToDevice, stream_));
  }
  HIP_CHECK(hipStreamSynchronize(stream_));
  injected_context_len_ = snapshot.valid_context_;
  staged_rows_ = 0;
}

void QwenDFlashGpuExecutor::RestorePersistentSnapshot(
    std::span<const std::uint8_t> payload) {
  skipped_history_.Forget();
  if (payload.size() < kDFlashGpuPersistentHeaderBytes ||
      !std::equal(kDFlashGpuPersistentMagic.begin(),
                  kDFlashGpuPersistentMagic.end(), payload.begin()) ||
      GetLittleEndian<std::uint32_t>(payload, 8) !=
          kDFlashGpuPersistentVersion ||
      GetLittleEndian<std::uint32_t>(payload, 12) !=
          kDFlashGpuPersistentHeaderBytes ||
      GetLittleEndian<std::uint64_t>(payload, 56) != history_capacity_) {
    throw std::invalid_argument("DFlash GPU persistent header is invalid");
  }
  const std::uint32_t num_layers = GetLittleEndian<std::uint32_t>(payload, 16);
  const std::uint32_t kv_width = GetLittleEndian<std::uint32_t>(payload, 20);
  const std::uint32_t max_context = GetLittleEndian<std::uint32_t>(payload, 24);
  const std::uint32_t valid_context =
      GetLittleEndian<std::uint32_t>(payload, 28);
  const std::size_t elements_per_layer =
      PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 32));
  const std::size_t payload_bytes =
      PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 40));
  const std::size_t total_bytes =
      PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 48));

  const std::size_t expected_kv_width =
      static_cast<std::size_t>(model_->GetConfig().num_key_value_heads) *
      model_->GetConfig().head_dim;
  if (expected_kv_width > std::numeric_limits<std::uint32_t>::max() ||
      num_layers != model_->GetDFlashConfig().num_layers ||
      kv_width != expected_kv_width || max_context != max_context_ ||
      valid_context > max_context_ ||
      (kv_width != 0 &&
       valid_context > std::numeric_limits<std::size_t>::max() / kv_width) ||
      elements_per_layer !=
          static_cast<std::size_t>(std::min(valid_context, history_capacity_)) *
              kv_width ||
      (elements_per_layer != 0 &&
       num_layers >
           std::numeric_limits<std::size_t>::max() / elements_per_layer)) {
    throw std::invalid_argument(
        "DFlash GPU persistent metadata is incompatible");
  }
  const std::size_t total_elements =
      static_cast<std::size_t>(num_layers) * elements_per_layer;
  if (total_elements >
      std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    throw std::overflow_error("DFlash GPU persistent size overflows");
  }
  const std::size_t bytes_per_kind = total_elements * sizeof(float);
  if (bytes_per_kind >
          std::numeric_limits<std::size_t>::max() - bytes_per_kind ||
      payload_bytes != bytes_per_kind + bytes_per_kind ||
      total_bytes != payload.size() ||
      CheckedPersistentAdd(kDFlashGpuPersistentHeaderBytes, payload_bytes) !=
          payload.size()) {
    throw std::invalid_argument(
        "DFlash GPU persistent payload size is invalid");
  }

  for (std::size_t layer = 0; layer < num_layers; ++layer) {
    if (elements_per_layer == 0) {
      continue;
    }
    const std::size_t layer_bytes = elements_per_layer * sizeof(float);
    const std::size_t layer_offset = layer * layer_bytes;
    HIP_CHECK(hipMemcpyAsync(
        d_injected_k_[layer],
        payload.data() + kDFlashGpuPersistentHeaderBytes + layer_offset,
        layer_bytes, hipMemcpyHostToDevice, stream_));
    HIP_CHECK(hipMemcpyAsync(d_injected_v_[layer],
                             payload.data() + kDFlashGpuPersistentHeaderBytes +
                                 bytes_per_kind + layer_offset,
                             layer_bytes, hipMemcpyHostToDevice, stream_));
  }
  HIP_CHECK(hipStreamSynchronize(stream_));
  injected_context_len_ = valid_context;
  staged_rows_ = 0;
}

void QwenDFlashGpuExecutor::Reset() noexcept {
  skipped_history_.Forget();
  // Attention only reads the valid prefix; new rows overwrite stale KV.
  injected_context_len_ = 0;
  staged_rows_ = 0;
}

bool QwenDFlashGpuExecutor::StageDeviceRows(std::span<const float> features,
                                            std::uint32_t position,
                                            std::uint32_t rows) {
  const auto width = GetTargetFeaturesSize();
  if (rows == 0 || position != injected_context_len_ + staged_rows_ ||
      features.size() != std::size_t{rows} * width) {
    return false;
  }
  if (rows > kStagedRows / 4) {
    return FlushStagedRows() && InjectDeviceRows(features, position, rows);
  }
  if (staged_rows_ + rows > kStagedRows && !FlushStagedRows()) {
    return false;
  }
  if (d_staged_ == nullptr) {
    AllocateBuffer(d_staged_, std::size_t{kStagedRows} * width);
  }
  // The target's next pass overwrites the borrowed rows, on its own stream.
  HIP_CHECK(hipMemcpyDtoDAsync(d_staged_ + std::size_t{staged_rows_} * width,
                               const_cast<float*>(features.data()),
                               features.size_bytes(), stream_));
  HIP_CHECK(hipStreamSynchronize(stream_));
  staged_rows_ += rows;
  return true;
}

bool QwenDFlashGpuExecutor::FlushStagedRows() {
  if (staged_rows_ == 0) {
    return true;
  }
  const auto rows = std::exchange(staged_rows_, 0U);
  return InjectDeviceRows(
      std::span<const float>(d_staged_,
                             std::size_t{rows} * GetTargetFeaturesSize()),
      injected_context_len_, rows);
}

bool QwenDFlashGpuExecutor::SkipTargetContext(std::uint32_t position,
                                              std::uint32_t num_tokens) {
  // Same contiguity and bounds contract as InjectTargetContext, minus the
  // feature payload: only the committed context length advances.
  if (position != injected_context_len_ || position > max_context_ ||
      num_tokens > max_context_ - position) {
    return false;
  }
  if (num_tokens == 0) {
    return true;
  }
  // The skipped rows can never enter the attention window while the request
  // that computed the skip is live, but a snapshot taken mid-prompt can be
  // restored into a shorter continuation whose window reaches them. Zero the
  // skipped ring slots so a restored drafter attends defined values instead
  // of stale memory.
  const std::size_t kv_dim =
      static_cast<std::size_t>(model_->GetConfig().num_key_value_heads) *
      model_->GetConfig().head_dim;
  skipped_history_.Advance(
      position, num_tokens, history_capacity_,
      [&](std::uint32_t slot, std::uint32_t count) {
        const std::size_t bytes =
            static_cast<std::size_t>(count) * kv_dim * sizeof(float);
        for (std::size_t layer = 0; layer < d_injected_k_.size(); ++layer) {
          HIP_CHECK(hipMemsetAsync(d_injected_k_[layer] + slot * kv_dim, 0,
                                   bytes, stream_));
          HIP_CHECK(hipMemsetAsync(d_injected_v_[layer] + slot * kv_dim, 0,
                                   bytes, stream_));
        }
      });
  injected_context_len_ = position + num_tokens;
  return true;
}

bool QwenDFlashGpuExecutor::InjectDeviceRows(std::span<const float> features,
                                             std::uint32_t position,
                                             std::uint32_t rows) {
  const auto width = GetTargetFeaturesSize();
  if (!rows || features.empty() || position != injected_context_len_ ||
      position > max_context_ || rows > max_context_ - position ||
      features.size() != std::size_t{rows} * width)
    return false;
  const auto expired = rows > history_capacity_ ? rows - history_capacity_ : 0U;
  bool ok = true;
  try {
    for (auto i = expired / injection_capacity_ * injection_capacity_;
         ok && i < rows;) {
      const auto count = std::min(injection_capacity_, rows - i);
      const auto chunk =
          features.subspan(std::size_t{i} * width, std::size_t{count} * width);
      ok =
          InjectTargetContextChunk(chunk, position + i, count, {}, chunk.data(),
                                   rows < kDFlashBatchedInjectRows);
      i += count;
    }
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    throw;
  }
  HIP_CHECK(hipStreamSynchronize(stream_));
  return ok;
}

bool QwenDFlashGpuExecutor::InjectTargetContext(
    std::span<const float> target_features, std::uint32_t position,
    std::uint32_t num_tokens, const DFlashTrace& trace) {
  const std::size_t width = GetTargetFeaturesSize();
  if (position != injected_context_len_ || position > max_context_ ||
      num_tokens > max_context_ - position ||
      target_features.size() != static_cast<std::size_t>(num_tokens) * width) {
    return false;
  }
  // Only the final attention window survives this injection. Skip complete
  // scratch chunks that it overwrites, keeping the original batch boundaries
  // and absolute RoPE positions for every surviving row.
  const auto expired =
      num_tokens > history_capacity_ ? num_tokens - history_capacity_ : 0U;
  const auto first_chunk =
      (expired / injection_capacity_) * injection_capacity_;
  if (async_inject_ && !trace &&
      num_tokens - first_chunk <= feature_stage_rows_) {
    // One upload of every surviving row; the host waits for the upload only.
    // The chunks below read the stage in stream order, with the same chunk
    // boundaries and kernels as the synchronous path.
    const std::size_t rows = num_tokens - first_chunk;
    HIP_CHECK(hipMemcpyAsync(
        d_feature_stage_,
        target_features.data() + static_cast<std::size_t>(first_chunk) * width,
        rows * width * sizeof(float), hipMemcpyHostToDevice, stream_));
    HIP_CHECK(hipEventRecord(stage_copied_, stream_));
    // The caller's rows must stay untouched until the upload is done, on
    // every exit path (a chunk can throw).
    struct UploadWait {
      hipEvent_t event;
      ~UploadWait() { (void)hipEventSynchronize(event); }
    } upload_wait{stage_copied_};
    bool ok = true;
    for (std::uint32_t offset = first_chunk; ok && offset < num_tokens;) {
      const auto count = std::min(injection_capacity_, num_tokens - offset);
      ok = InjectTargetContextChunk(
          target_features.subspan(static_cast<std::size_t>(offset) * width,
                                  static_cast<std::size_t>(count) * width),
          position + offset, count, trace,
          d_feature_stage_ +
              static_cast<std::size_t>(offset - first_chunk) * width,
          num_tokens < kDFlashBatchedInjectRows);
      offset += count;
    }
    return ok;
  }
  for (std::uint32_t offset = first_chunk; offset < num_tokens;) {
    const auto count = std::min(injection_capacity_, num_tokens - offset);
    if (!InjectTargetContextChunk(
            target_features.subspan(static_cast<std::size_t>(offset) * width,
                                    static_cast<std::size_t>(count) * width),
            position + offset, count, trace, nullptr,
            num_tokens < kDFlashBatchedInjectRows)) {
      return false;
    }
    offset += count;
  }
  return true;
}

bool QwenDFlashGpuExecutor::InjectTargetContextChunk(
    std::span<const float> target_features, std::uint32_t position,
    std::uint32_t num_tokens, const DFlashTrace& trace,
    const float* device_features, bool short_injection) {
  skipped_history_.Forget();
  const auto& weights = model_->GetWeights();
  const auto& cfg = model_->GetConfig();
  const std::size_t hidden_size = cfg.hidden_size;
  const std::size_t enc_in_dim = GetTargetFeaturesSize();
  const std::size_t kv_dim =
      static_cast<std::size_t>(cfg.num_key_value_heads) * cfg.head_dim;

  if (target_features.size() != num_tokens * enc_in_dim ||
      position + num_tokens > max_context_) {
    return false;
  }

  // Upload target features (the asynchronous path staged them already)
  const float* features = device_features;
  if (features == nullptr) {
    const std::size_t bytes = target_features.size() * sizeof(float);
    const auto cpy_err =
        hipMemcpyAsync(d_target_features_, target_features.data(), bytes,
                       hipMemcpyHostToDevice, stream_);
    if (cpy_err != hipSuccess) {
      return false;
    }
    features = d_target_features_;
  }

  // A short injection reads the 4-bit copies (SUPERROC_DFLASH_BLOCK4 level
  // 2 or more) when those exist; every chunk of a longer one keeps BF16.
  // A matrix kept in the file's Q4_K or Q6_K serves every injection below
  // the prompt size and runs through the launcher of the block's Q.
  const auto inject_gemm = [&](const models::QwenTensorRef& weight,
                               const models::QwenTensorRef& copy,
                               const float* input, float* output,
                               std::size_t output_size,
                               std::size_t input_size) {
    if (short_injection && !copy.empty() && num_tokens != 0 &&
        num_tokens < kDFlashBatchedInjectRows &&
        (copy.type == core::GgmlType::kQ4_K ||
         copy.type == core::GgmlType::kQ6_K)) {
      LaunchBatchedQuantGEMMFp32(copy.type, copy.data, input, output,
                                 num_tokens, output_size, input_size, stream_);
      return;
    }
    const models::QwenTensorRef& chosen =
        short_injection && num_tokens <= kDFlashMaxSharedBatch && !copy.empty()
            ? copy
            : weight;
    RunInjectGemm(chosen, input, output, num_tokens, output_size, input_size,
                  /*allow_batched=*/true);
  };

  // FC Projection & Norm
  inject_gemm(weights.fc_projection, weights.fc_projection_block4, features,
              d_fused_features_, hidden_size, enc_in_dim);

  LaunchBatchedRMSNorm(d_fused_features_,
                       static_cast<const float*>(weights.fc_norm.data),
                       d_block_normed_, nullptr, num_tokens, hidden_size,
                       weights.config.norm_eps_pre, stream_);
  const auto prefix =
      trace ? "context." + std::to_string(position) + "." : std::string{};
  if (trace)
    TraceTensor(trace, prefix + "normalized", d_block_normed_,
                num_tokens * hidden_size, stream_);

  // Project and store K / V for each draft layer
  for (std::size_t i = 0; i < weights.layers.size(); ++i) {
    const auto& dflash_layer = weights.layers[i];
    const auto& layer = dflash_layer.transformer;
    if (layer.attn_k.data != nullptr && layer.attn_v.data != nullptr) {
      inject_gemm(layer.attn_k, dflash_layer.attn_k_block4, d_block_normed_,
                  d_k_block_, kv_dim, hidden_size);
      inject_gemm(layer.attn_v, dflash_layer.attn_v_block4, d_block_normed_,
                  d_v_block_, kv_dim, hidden_size);
    }

    if (layer.attn_k_norm.data != nullptr) {
      NormalizeAndRotateQK(nullptr, d_k_block_, nullptr,
                           static_cast<const float*>(layer.attn_k_norm.data),
                           cfg, 0, num_tokens, position, stream_);
    } else {
      LaunchBatchedRoPE(nullptr, d_k_block_, num_tokens, 0,
                        cfg.num_key_value_heads, cfg.head_dim, cfg.rotary_dim,
                        position, cfg.rope_theta, stream_);
    }

    if (trace) {
      const auto layer_prefix = prefix + std::to_string(i) + ".";
      TraceTensor(trace, layer_prefix + "k", d_k_block_, num_tokens * kv_dim,
                  stream_);
      TraceTensor(trace, layer_prefix + "v", d_v_block_, num_tokens * kv_dim,
                  stream_);
    }

    // Split a write that crosses the physical end of the ring.
    for (std::uint32_t offset = 0; offset < num_tokens;) {
      const auto slot = (position + offset) % history_capacity_;
      const auto count =
          std::min(num_tokens - offset, history_capacity_ - slot);
      const std::size_t cache_bytes = count * kv_dim * sizeof(float);
      HIP_CHECK(hipMemcpyAsync(d_injected_k_[i] + slot * kv_dim,
                               d_k_block_ + offset * kv_dim, cache_bytes,
                               hipMemcpyDeviceToDevice, stream_));
      HIP_CHECK(hipMemcpyAsync(d_injected_v_[i] + slot * kv_dim,
                               d_v_block_ + offset * kv_dim, cache_bytes,
                               hipMemcpyDeviceToDevice, stream_));
      offset += count;
    }
  }

  injected_context_len_ =
      std::max(injected_context_len_, position + num_tokens);
  if (device_features == nullptr) {
    (void)hipStreamSynchronize(stream_);
  }
  return true;
}

void QwenDFlashGpuExecutor::EnableAsyncInjection() {
  if (async_inject_) {
    return;
  }
  // Rows one injection can upload: the window plus the partial chunk that
  // keeps the original chunk boundaries.
  const std::size_t rows =
      static_cast<std::size_t>(history_capacity_) + injection_capacity_;
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_feature_stage_),
                      rows * GetTargetFeaturesSize() * sizeof(float)));
  HIP_CHECK(hipEventCreateWithFlags(&stage_copied_, hipEventDisableTiming));
  // Readers of this executor's work wait on its stream or its events, never
  // on the legacy default stream: move to a non-blocking stream.
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  HIP_CHECK(hipStreamSynchronize(stream_));
  HIPBLAS_CHECK(hipblasSetStream(hipblas_handle_, stream));
  (void)superroc_fp4_slot_stream_detach(stream_);
  (void)hipStreamDestroy(stream_);
  stream_ = stream;
  AttachHeadRows(model_->GetConfig(), model_->GetWeights().output,
                 model_->GetDFlashConfig().block_size, stream_);
  feature_stage_rows_ = rows;
  spare_bytes_ =
      static_cast<std::size_t>(model_->GetDFlashConfig().num_layers) *
      history_capacity_ * model_->GetConfig().num_key_value_heads *
      model_->GetConfig().head_dim * sizeof(float);
  HIP_CHECK(hipMalloc(&spare_k_, spare_bytes_));
  HIP_CHECK(hipMalloc(&spare_v_, spare_bytes_));
  // The stage and the spare pair are session scratch; the claim counts the
  // same bytes (EstimateMemoryUsage, AsyncInjectionBytes).
  scratch_bytes_ += AsyncInjectionBytes(*model_, max_context_);
  async_inject_ = true;
}

bool QwenDFlashGpuExecutor::TakeSpareSnapshotBuffers(void** k, void** v) const {
  {
    const std::lock_guard<std::mutex> lock(spare_mutex_);
    if (spare_k_ == nullptr || spare_v_ == nullptr) {
      return false;
    }
    *k = std::exchange(spare_k_, nullptr);
    *v = std::exchange(spare_v_, nullptr);
  }
  RefillSpareSnapshotBuffers();
  return true;
}

void QwenDFlashGpuExecutor::RefillSpareSnapshotBuffers() const {
  const std::lock_guard<std::mutex> fill_lock(spare_fill_mutex_);
  if (spare_fill_.valid()) {
    spare_fill_.wait();
  }
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  spare_fill_ = std::async(std::launch::async, [this, device] {
    void* k = nullptr;
    void* v = nullptr;
    if (hipSetDevice(device) != hipSuccess ||
        hipMalloc(&k, spare_bytes_) != hipSuccess ||
        hipMalloc(&v, spare_bytes_) != hipSuccess) {
      if (k != nullptr) {
        (void)hipFree(k);
      }
      return;  // the next snapshot allocates on the request path
    }
    const std::lock_guard<std::mutex> lock(spare_mutex_);
    spare_k_ = k;
    spare_v_ = v;
  });
}

void QwenDFlashGpuExecutor::Settle() const {
  if (async_inject_) {
    HIP_CHECK(hipStreamSynchronize(stream_));
  }
}

std::vector<tokenization::TokenId> QwenDFlashGpuExecutor::ForwardBlock(
    tokenization::TokenId anchor_token, std::uint32_t current_pos,
    std::uint32_t draft_count, float temperature,
    std::span<const float> sample_uniforms, std::vector<float>* out_confidences,
    std::vector<tokenization::TokenId>* out_candidate_ids,
    std::vector<float>* out_candidate_probabilities, const DFlashTrace& trace,
    bool draft_subset) {
  const auto& weights = model_->GetWeights();
  const auto& cfg = model_->GetConfig();
  const auto& df_cfg = model_->GetDFlashConfig();
  const std::size_t vocab_size = cfg.vocab_size;

  // Selector anchor sampling emits the anchor row as a draft, so the cap
  // is the whole block. Confidences start one past that last id.
  const bool selector_anchor = df_cfg.has_selector && df_cfg.sample_from_anchor;
  const bool dspark_anchor = DsparkAnchorLayout(df_cfg) || selector_anchor;
  const std::uint32_t draft_cap =
      df_cfg.block_size == 0
          ? 0U
          : (selector_anchor ? df_cfg.block_size : df_cfg.block_size - 1U);
  draft_count = std::min(draft_count, draft_cap);
  if (anchor_token >= vocab_size || df_cfg.mask_token_id >= vocab_size ||
      current_pos != injected_context_len_ || current_pos >= max_context_) {
    throw std::invalid_argument(
        "DFlash block token or committed position is invalid");
  }
  draft_count = std::min(draft_count, max_context_ - current_pos - 1U);
  if (!std::isfinite(temperature) || temperature < 0.0F) {
    throw std::invalid_argument(
        "DFlash sampling temperature must be finite and nonnegative");
  }
  if (temperature > 0.0F && sample_uniforms.size() < draft_count) {
    throw std::invalid_argument(
        "DFlash sampled drafting requires one random value per proposal");
  }
  if (draft_count == 0) {
    if (out_confidences != nullptr) {
      out_confidences->clear();
    }
    if (out_candidate_ids != nullptr) {
      out_candidate_ids->clear();
    }
    if (out_candidate_probabilities != nullptr) {
      out_candidate_probabilities->clear();
    }
    return {};
  }
  g_dspark_prof.Ensure();
  const std::uint32_t block_count =
      dspark_anchor ? draft_count : draft_count + 1U;

  // Greedy, untraced blocks draft over the trimmed vocabulary; every other
  // block keeps the full unembed. The head rows land slot-major with stride
  // H in d_logits_, the tail rows slot-major with stride (V - T) in
  // d_logits_tail_. Opt-in fallback: with the switch on, a greedy block
  // trims only when the backend's per-request table fits this cycle
  // (draft_subset); a miss keeps the full unembed. With the switch off
  // draft_subset is ignored and the trim decision is exactly the old one.
  const bool vocab_fallback = DraftVocabFallbackEnabled();
  const bool trimmed = draft_rows_ != 0 && temperature == 0.0F &&
                       trace == nullptr && (!vocab_fallback || draft_subset);
  // Shortlist route (SUPERROC_DFLASH_SHORTLIST at load built the copy):
  // rank the full vocabulary with the draft-only low-precision head,
  // then rescore the shortlisted rows exactly against the Q8_0 head
  // inside the selector launch. Traced and trimmed blocks keep today's
  // route, as does any drafter without a selector. The Q2_K copy's
  // custom GEMV serves at most 8 proposal rows, so wider blocks keep
  // the full head.
  // Path-share confidences keep the full head: the two were never combined.
  const bool path_share =
      greedy_path_share_ && out_confidences != nullptr && temperature == 0.0F;
  const bool use_shortlist =
      !weights.output_shortlist.empty() && df_cfg.has_selector && !trimmed &&
      !path_share && trace == nullptr &&
      (weights.output_shortlist.type != core::GgmlType::kQ2_K ||
       draft_count <= 8U);
  const bool use_table = trimmed && vocab_fallback && d_draft_ids_ != nullptr;
  // SUPERROC_DFLASH_P_MIN (greedy only): the selector's vocabulary scan also
  // accumulates each chunk's log-sum-exp, so the greedy finalize stores each
  // slot's top-1 softmax probability as the confidence. Unset, or sampled,
  // keeps today's 1.0 (greedy) and path probability (sampled) exactly.
  const float p_min_gate = DsparkEnvFloat("SUPERROC_DFLASH_P_MIN", 0.0F);
  const bool selector_p_gate =
      df_cfg.has_selector && out_confidences != nullptr &&
      (temperature == 0.0F
           ? !path_share && (p_min_gate > 0.0F || greedy_slot_probabilities_)
           : sampled_slot_probabilities_);

  // Slot zero stays the selector's predecessor until its first step. Proposal
  // slots start as masks and are overwritten only after the embedding lookup.
  // Keep the upload source alive through the final stream synchronization.
  std::vector<tokenization::TokenId> block_tokens(block_count,
                                                  df_cfg.mask_token_id);
  block_tokens.front() = anchor_token;
  if (g_dspark_prof.on) {
    HIP_CHECK(hipEventRecord(g_dspark_prof.ev[0], stream_));
  }
  static_assert(sizeof(tokenization::TokenId) == sizeof(std::uint32_t));
  if (block_tokens.size() > df_cfg.block_size) {
    throw std::logic_error("DFlash block exceeds the block size");
  }
  // Reuse the pinned per-executor transfer lifetime. Recreate all
  // bits from live sampler state each cycle to avoid stale sessions.
  const std::uint32_t* presence84 = nullptr;
  if (greedy_path_share_ && bias84_ > 0.F && temperature == 0.F &&
      vocab_size == 248320 && !seen84_.empty()) {
    auto* bits = h_block_io_ + 3 * df_cfg.block_size;
    std::fill_n(bits, 7760, 0U);
    for (auto id : seen84_)
      if (id < vocab_size)
        bits[id >> 5] |= 1U << (id & 31);
    auto* dst = reinterpret_cast<std::uint32_t*>(d_selector_uniforms_ +
                                                 df_cfg.block_size);
    HIP_CHECK(hipMemcpyAsync(dst, bits, 7760 * sizeof(*bits),
                             hipMemcpyHostToDevice, stream_));
    presence84 = dst;
  }
  std::memcpy(h_block_io_, block_tokens.data(),
              block_tokens.size() * sizeof(block_tokens.front()));
  HIP_CHECK(hipMemcpyAsync(d_out_token_, h_block_io_,
                           block_tokens.size() * sizeof(block_tokens.front()),
                           hipMemcpyHostToDevice, stream_));
  if (temperature > 0.0F) {
    const auto uniform_copy = hipMemcpyAsync(
        d_selector_uniforms_, sample_uniforms.data(),
        draft_count * sizeof(float), hipMemcpyHostToDevice, stream_);
    if (uniform_copy != hipSuccess) {
      throw std::runtime_error("DFlash GPU sampling upload failed");
    }
  }

  const bool want_candidates = out_candidate_ids != nullptr;
  const bool want_candidate_probabilities =
      out_candidate_probabilities != nullptr;
  draft_count = EnqueueBlock(
      block_count, draft_count, current_pos, temperature, dspark_anchor,
      trimmed, use_shortlist, use_table, selector_p_gate, want_candidates,
      want_candidate_probabilities, path_share, presence84, trace);

  std::vector<tokenization::TokenId> tokens(draft_count, 0);
  if (g_dspark_prof.on) {
    HIP_CHECK(hipEventRecord(g_dspark_prof.ev[3], stream_));
  }
  if (draft_count == 0) {
    if (g_dspark_prof.on) {
      HIP_CHECK(hipEventRecord(g_dspark_prof.ev[5], stream_));
      HIP_CHECK(hipEventRecord(g_dspark_prof.ev[4], stream_));
    }
    if (!SettleDraftPass()) {
      throw std::runtime_error("DFlash GPU block synchronization failed");
    }
    g_dspark_prof.Record(0);
    if (out_confidences != nullptr) {
      out_confidences->clear();
    }
    if (out_candidate_ids != nullptr) {
      out_candidate_ids->clear();
    }
    if (out_candidate_probabilities != nullptr) {
      out_candidate_probabilities->clear();
    }
    return {};
  }

  const std::size_t block_size = df_cfg.block_size;
  if (publish_enqueued_) {
    // The pass wrote its drafts into coherent host memory; one wait for
    // its queue replaces the blocking device-to-host copies.
    if (g_dspark_prof.on) {
      HIP_CHECK(hipEventRecord(g_dspark_prof.ev[4], stream_));
    }
    if (!SettleDraftPass()) {
      throw std::runtime_error("DFlash GPU block synchronization failed");
    }
    publish_enqueued_ = false;
    std::memcpy(tokens.data(), h_publish_, draft_count * sizeof(std::uint32_t));
    if (out_confidences != nullptr) {
      out_confidences->resize(draft_count);
      std::memcpy(out_confidences->data(),
                  reinterpret_cast<const float*>(h_publish_ + block_size),
                  draft_count * sizeof(float));
    }
    const std::size_t candidate_count =
        static_cast<std::size_t>(draft_count) * df_cfg.selector_top_k;
    if (out_candidate_ids != nullptr) {
      out_candidate_ids->resize(candidate_count);
      std::memcpy(out_candidate_ids->data(), h_publish_ + 2 * block_size,
                  candidate_count * sizeof(tokenization::TokenId));
    }
    if (out_candidate_probabilities != nullptr) {
      out_candidate_probabilities->resize(candidate_count);
      std::memcpy(
          out_candidate_probabilities->data(),
          reinterpret_cast<const float*>(h_publish_ + 2 * block_size +
                                         block_size * df_cfg.selector_top_k),
          candidate_count * sizeof(float));
    }
    g_dspark_prof.Record(draft_count);
    return tokens;
  }

  // Tokens are d_out_token_[1, 1 + draft_count). Confidences are a separate
  // span at d_confidences_, one slot past the last token index.
  std::uint32_t* readback = h_block_io_ + block_size;
  const auto token_copy = hipMemcpyAsync(readback, d_out_token_ + 1U,
                                         draft_count * sizeof(std::uint32_t),
                                         hipMemcpyDeviceToHost, stream_);
  if (token_copy != hipSuccess) {
    throw std::runtime_error("DFlash GPU selector download failed");
  }
  if (out_confidences != nullptr) {
    out_confidences->resize(draft_count);
    const auto confidence_copy = hipMemcpyAsync(
        out_confidences->data(), d_confidences_, draft_count * sizeof(float),
        hipMemcpyDeviceToHost, stream_);
    if (confidence_copy != hipSuccess) {
      throw std::runtime_error("DFlash GPU selector download failed");
    }
  }
  const std::size_t candidate_count =
      static_cast<std::size_t>(draft_count) * df_cfg.selector_top_k;
  if (out_candidate_ids != nullptr) {
    out_candidate_ids->resize(candidate_count);
    const auto candidate_copy =
        hipMemcpyAsync(out_candidate_ids->data(), d_selector_candidate_ids_,
                       candidate_count * sizeof(tokenization::TokenId),
                       hipMemcpyDeviceToHost, stream_);
    if (candidate_copy != hipSuccess) {
      throw std::runtime_error("DFlash GPU candidate download failed");
    }
  }
  if (out_candidate_probabilities != nullptr) {
    out_candidate_probabilities->resize(candidate_count);
    const auto probability_copy = hipMemcpyAsync(
        out_candidate_probabilities->data(),
        d_selector_candidate_probabilities_, candidate_count * sizeof(float),
        hipMemcpyDeviceToHost, stream_);
    if (probability_copy != hipSuccess) {
      throw std::runtime_error(
          "DFlash GPU candidate probability download failed");
    }
  }
  if (g_dspark_prof.on) {
    HIP_CHECK(hipEventRecord(g_dspark_prof.ev[4], stream_));
  }
  if (hipStreamSynchronize(stream_) != hipSuccess) {
    throw std::runtime_error("DFlash GPU block synchronization failed");
  }
  std::memcpy(tokens.data(), readback, draft_count * sizeof(std::uint32_t));
  g_dspark_prof.Record(draft_count);

  return tokens;
}

bool QwenDFlashGpuExecutor::SettleDraftPass() {
  if (draft_settle_ == 2) {
    std::string error;
    const bool ok = active_direct_ != nullptr && active_direct_->Wait(&error);
    active_direct_.reset();
    draft_settle_ = 0;
    return ok;
  }
  draft_settle_ = 0;
  return hipStreamSynchronize(stream_) == hipSuccess;
}

std::uint32_t QwenDFlashGpuExecutor::EnqueueBlockLaunched(
    std::uint32_t block_count, std::uint32_t draft_count,
    std::uint32_t current_pos, float temperature, bool dspark_anchor,
    bool trimmed, bool use_shortlist, bool use_table, bool selector_p_gate,
    bool want_candidates, bool want_candidate_probabilities, bool path_share,
    const std::uint32_t* presence84, const DFlashTrace& trace, bool captured) {
  const auto& weights = model_->GetWeights();
  const auto& cfg = model_->GetConfig();
  const auto& df_cfg = model_->GetDFlashConfig();
  const std::size_t hidden_size = cfg.hidden_size;
  const std::size_t intermediate_size = cfg.intermediate_size;
  const std::size_t num_q_heads = cfg.num_attention_heads;
  const std::size_t num_kv_heads = cfg.num_key_value_heads;
  const std::size_t head_dim = cfg.head_dim;
  const std::size_t q_dim = cfg.AttentionSize();
  const std::size_t kv_dim = static_cast<std::size_t>(num_kv_heads) * head_dim;
  const std::size_t vocab_size = cfg.vocab_size;
  const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
  const std::size_t dynamic_size = df_cfg.DynamicCoefficientCount(hidden_size);

  if (weights.token_embedding.data != nullptr) {
    LaunchBatchedEmbeddingLookup(
        weights.token_embedding.data, weights.token_embedding.type,
        d_out_token_, d_block_hidden_, block_count, hidden_size, stream_);
  }
  if (!weights.embedding_norm.empty()) {
    // A target that normalizes its token embedding (Inkling 2): every block
    // row, anchor and masks, enters the stack normalized.
    LaunchBatchedRMSNorm(d_block_hidden_,
                         static_cast<const float*>(weights.embedding_norm.data),
                         d_block_normed_, nullptr, block_count, hidden_size,
                         weights.config.norm_eps_pre, stream_);
    HIP_CHECK(hipMemcpyAsync(d_block_hidden_, d_block_normed_,
                             block_count * hidden_size * sizeof(float),
                             hipMemcpyDeviceToDevice, stream_));
  }
  TraceTensor(trace, "embedding", d_block_hidden_, block_count * hidden_size,
              stream_);

  // Borrow the BF16 conversion buffer on this same draft stream. Allocate()
  // guarantees at least block_size * intermediate_size elements. The callback
  // checks the padded Q8_1 size and reserves group storage after the input.
  // This scope excludes context injection, batching, traces and sampling.
  const auto project77 = [&](unsigned bit, const models::QwenTensorRef& w,
                             const models::QwenTensorRef* up, const float* x,
                             float* y, std::size_t n, std::size_t m,
                             std::size_t k) {
    if (!(draft77_mode_ & bit) || !draft77_op_ || trace || temperature != 0.F ||
        want_candidates || want_candidate_probabilities)
      return false;
    const auto bytes = std::size_t(df_cfg.block_size) * intermediate_size *
                       sizeof(hip_bfloat16);
    const bool used =
        draft77_op_(bit, w, up, x, y, n, m, k, d_bf16_input_, bytes, stream_);
    if (used && !(draft77_seen_ & bit)) {
      draft77_seen_ |= bit;
      std::fprintf(stderr, "Q4_DRAFT77 op=%u type=%u rows=%zu m=%zu k=%zu\n",
                   bit, unsigned(w.type), n, m, k);
    }
    return used;
  };

  // Part B fused conv+add+norm (SUPERROC_DFLASH_CONV_FUSE): the second
  // fusion of a layer writes the next layer's attention norm (or the
  // final output norm) into d_block_normed_, so the next norm launch is
  // already done. Traced blocks keep the separate launches: the fused
  // kernel does not materialize the conv output they read back.
  const bool conv_fuse = ConvFuseEnabled() && df_cfg.has_dynamic_conv &&
                         !trace && df_cfg.conv_group_size != 0 &&
                         hidden_size % df_cfg.conv_group_size == 0;
  bool normed_ready = false;

  // Five DFlash-2 decoder blocks.
  for (std::size_t i = 0; i < df_cfg.num_layers; ++i) {
    const auto& dflash_layer = weights.layers[i];
    const auto& layer = dflash_layer.transformer;
    const auto emit = [&](std::string_view stage, const float* data,
                          std::size_t width) {
      if (trace)
        TraceTensor(trace,
                    "layer." + std::to_string(i) + "." + std::string(stage),
                    data, block_count * width, stream_);
    };

    if (!normed_ready) {
      LaunchBatchedRMSNorm(d_block_hidden_,
                           static_cast<const float*>(layer.attn_norm.data),
                           d_block_normed_, nullptr, block_count, hidden_size,
                           weights.config.norm_eps_pre, stream_);
    }
    normed_ready = false;
    emit("attn_norm", d_block_normed_, hidden_size);

    const float* attn_in = d_block_normed_;
    if (df_cfg.has_dynamic_conv) {
      RunBlockGemm(dflash_layer.attention_conv_projection, d_block_normed_,
                   d_dynamic_coefficients_, block_count, dynamic_size,
                   hidden_size);
      kernels::LaunchDFlashGroupedDynamicConv(
          d_block_normed_, d_dynamic_coefficients_,
          static_cast<const float*>(dflash_layer.attention_conv_base.data),
          d_conv_hidden_, block_count, hidden_size, df_cfg.conv_kernel_size,
          df_cfg.conv_group_size, 0, stream_);
      emit("attn_conv_in", d_conv_hidden_, hidden_size);
      attn_in = d_conv_hidden_;
    }

    // Attention copies (SUPERROC_DFLASH_BLOCK4 levels 2 and 3): each
    // projection runs from its 4-bit copy when that exists.
    const models::QwenTensorRef& attn_q_w = dflash_layer.attn_q_block4.empty()
                                                ? layer.attn_q
                                                : dflash_layer.attn_q_block4;
    const models::QwenTensorRef& attn_k_w = dflash_layer.attn_k_block4.empty()
                                                ? layer.attn_k
                                                : dflash_layer.attn_k_block4;
    const models::QwenTensorRef& attn_v_w = dflash_layer.attn_v_block4.empty()
                                                ? layer.attn_v
                                                : dflash_layer.attn_v_block4;
    const models::QwenTensorRef& attn_output_w =
        dflash_layer.attn_output_block4.empty()
            ? layer.attn_output
            : dflash_layer.attn_output_block4;
    RunBlockGemm(attn_q_w, attn_in, d_q_, block_count, q_dim, hidden_size);
    if (captured) {
      // The K projection reads nothing the Q projection wrote.
      DirectOverlap();
    }
    RunBlockGemm(attn_k_w, attn_in, d_k_block_, block_count, kv_dim,
                 hidden_size);
    RunBlockGemm(attn_v_w, attn_in, d_v_block_, block_count, kv_dim,
                 hidden_size);

    if (captured) {
      kernels::LaunchDFlashQKNormRoPEDevicePos(
          d_q_, d_k_block_, static_cast<const float*>(layer.attn_q_norm.data),
          static_cast<const float*>(layer.attn_k_norm.data), d_current_pos_,
          static_cast<std::uint32_t>(block_count),
          static_cast<std::uint32_t>(num_q_heads),
          static_cast<std::uint32_t>(num_kv_heads),
          static_cast<std::uint32_t>(head_dim),
          static_cast<std::uint32_t>(cfg.rotary_dim), cfg.rope_theta,
          cfg.norm_eps_pre, stream_);
    } else {
      NormalizeAndRotateQK(d_q_, d_k_block_,
                           static_cast<const float*>(layer.attn_q_norm.data),
                           static_cast<const float*>(layer.attn_k_norm.data),
                           cfg, num_q_heads, block_count, current_pos, stream_);
    }
    emit("q", d_q_, q_dim);
    emit("k", d_k_block_, kv_dim);
    emit("v", d_v_block_, kv_dim);

    const std::uint32_t history_length =
        std::min(current_pos, injected_context_len_);
    if (!BenchSkipDflashAttn() &&
        kernels::LaunchDFlashNonCausalAttentionMatrix(
            d_q_, d_injected_k_[i], d_injected_v_[i], d_k_block_, d_v_block_,
            d_attn_out_, current_pos, history_length,
            static_cast<std::uint32_t>(block_count), df_cfg.sliding_window,
            static_cast<std::uint32_t>(num_q_heads),
            static_cast<std::uint32_t>(num_kv_heads),
            static_cast<std::uint32_t>(head_dim), scale, stream_,
            history_capacity_, d_attn_split_, attn_split_elements_,
            df_cfg.causal, captured ? d_current_pos_ : nullptr)) {
      // Done in one read of the window.
    } else if (captured) {
      kernels::LaunchDFlashNonCausalAttentionDevicePos(
          d_q_, d_injected_k_[i], d_injected_v_[i], d_k_block_, d_v_block_,
          d_attn_out_, d_current_pos_, static_cast<std::uint32_t>(block_count),
          df_cfg.sliding_window, static_cast<std::uint32_t>(num_q_heads),
          static_cast<std::uint32_t>(num_kv_heads),
          static_cast<std::uint32_t>(head_dim), scale, stream_,
          history_capacity_, df_cfg.causal);
    } else if (!BenchSkipDflashAttn()) {
      // Rows route only past the drafter window edge: untruncated histories
      // stay on the wave route (it measured slower below the window).
      const bool rows_route =
          UseDflashAttnRows() && !df_cfg.causal && df_cfg.sliding_window != 0 &&
          current_pos + static_cast<std::uint32_t>(block_count) >
              df_cfg.sliding_window &&
          kernels::DFlashAttentionSplitRowsFits(
              static_cast<std::uint32_t>(block_count),
              static_cast<std::uint32_t>(num_q_heads),
              static_cast<std::uint32_t>(num_kv_heads),
              static_cast<std::uint32_t>(head_dim));
      if (rows_route) {
        kernels::LaunchDFlashNonCausalAttentionSplitRows(
            d_q_, d_injected_k_[i], d_injected_v_[i], d_k_block_, d_v_block_,
            d_attn_out_, current_pos, history_length,
            static_cast<std::uint32_t>(block_count), df_cfg.sliding_window,
            static_cast<std::uint32_t>(num_q_heads),
            static_cast<std::uint32_t>(num_kv_heads),
            static_cast<std::uint32_t>(head_dim), scale, stream_,
            history_capacity_, d_attn_split_, attn_split_elements_, 0);
      } else {
        kernels::LaunchDFlashNonCausalAttention(
            d_q_, d_injected_k_[i], d_injected_v_[i], d_k_block_, d_v_block_,
            d_attn_out_, current_pos, history_length,
            static_cast<std::uint32_t>(block_count), df_cfg.sliding_window,
            static_cast<std::uint32_t>(num_q_heads),
            static_cast<std::uint32_t>(num_kv_heads),
            static_cast<std::uint32_t>(head_dim), scale, stream_,
            history_capacity_, d_attn_split_, attn_split_elements_,
            df_cfg.causal);
      }
    }
    emit("attention", d_attn_out_, q_dim);

    RunBlockGemm(attn_output_w, d_attn_out_, d_fused_features_, block_count,
                 hidden_size, q_dim);
    emit("attn_output", d_fused_features_, hidden_size);
    if (conv_fuse && layer.ffn_norm.data != nullptr) {
      kernels::LaunchDFlashConvResidualRMSNorm(
          d_fused_features_, d_dynamic_coefficients_,
          static_cast<const float*>(dflash_layer.attention_conv_base.data),
          d_block_hidden_, d_block_hidden_,
          static_cast<const float*>(layer.ffn_norm.data), d_block_normed_,
          static_cast<std::uint32_t>(block_count),
          static_cast<std::uint32_t>(hidden_size), df_cfg.conv_kernel_size,
          df_cfg.conv_group_size, 1, weights.config.norm_eps_pre, stream_);
    } else {
      const float* attn_residual_in = d_fused_features_;
      if (df_cfg.has_dynamic_conv) {
        kernels::LaunchDFlashGroupedDynamicConv(
            d_fused_features_, d_dynamic_coefficients_,
            static_cast<const float*>(dflash_layer.attention_conv_base.data),
            d_conv_hidden_, block_count, hidden_size, df_cfg.conv_kernel_size,
            df_cfg.conv_group_size, 1, stream_);
        emit("attn_conv_out", d_conv_hidden_, hidden_size);
        attn_residual_in = d_conv_hidden_;
      }

      LaunchBatchedResidualAdd(d_block_hidden_, attn_residual_in,
                               d_block_hidden_, block_count, hidden_size,
                               stream_);
      LaunchBatchedRMSNorm(d_block_hidden_,
                           static_cast<const float*>(layer.ffn_norm.data),
                           d_block_normed_, nullptr, block_count, hidden_size,
                           weights.config.norm_eps_pre, stream_);
    }
    emit("attn_residual", d_block_hidden_, hidden_size);
    emit("ffn_norm", d_block_normed_, hidden_size);

    const float* ffn_in = d_block_normed_;
    if (df_cfg.has_dynamic_conv) {
      RunBlockGemm(dflash_layer.ffn_conv_projection, d_block_normed_,
                   d_dynamic_coefficients_, block_count, dynamic_size,
                   hidden_size);
      kernels::LaunchDFlashGroupedDynamicConv(
          d_block_normed_, d_dynamic_coefficients_,
          static_cast<const float*>(dflash_layer.ffn_conv_base.data),
          d_conv_hidden_, block_count, hidden_size, df_cfg.conv_kernel_size,
          df_cfg.conv_group_size, 0, stream_);
      emit("ffn_conv_in", d_conv_hidden_, hidden_size);
      ffn_in = d_conv_hidden_;
    }

    // Part D copies (built at load under SUPERROC_DFLASH_BLOCK4):
    // the three feed-forward projections run from their 4-bit copies
    // when those exist; the conv projections keep their weights.
    const models::QwenTensorRef& ffn_gate_w =
        dflash_layer.ffn_gate_block4.empty() ? layer.ffn_gate
                                             : dflash_layer.ffn_gate_block4;
    const models::QwenTensorRef& ffn_up_w = dflash_layer.ffn_up_block4.empty()
                                                ? layer.ffn_up
                                                : dflash_layer.ffn_up_block4;
    const models::QwenTensorRef& ffn_down_w =
        dflash_layer.ffn_down_block4.empty() ? layer.ffn_down
                                             : dflash_layer.ffn_down_block4;
    // Part B SiLU fold (SUPERROC_DFLASH_SILU_FOLD): the up projection
    // writes silu(gate) * up straight into the down input. Only the
    // generic small-batch Q8 geometry is folded; shapes that take a
    // specialized geometry in the GEMM launcher keep the three launches.
    const char* flint_vrows =
        ::superroc::core::GetEnv("SUPERROC_FLINT_VROWS_WAVES");
    const bool silu_fold =
        SiluFoldEnabled() && !BenchSkipDflashGemm() &&
        ffn_gate_w.type == core::GgmlType::kQ8_0 &&
        ffn_up_w.type == core::GgmlType::kQ8_0 && block_count >= 1 &&
        block_count <= 8 && block_count != 6 &&
        !(intermediate_size == 5120 && hidden_size == 17408) &&
        !(intermediate_size == 34816 && hidden_size == 5120) &&
        !(hidden_size == 5120 &&
          (intermediate_size == 48 || intermediate_size == 96)) &&
        !(flint_vrows != nullptr && flint_vrows[0] == '1' &&
          flint_vrows[1] == '\0' && block_count >= 2 && block_count <= 4 &&
          intermediate_size <= 4096 && hidden_size <= 4096);
    if (!project77(2, layer.ffn_gate, &layer.ffn_up, ffn_in, d_ffn_gate_,
                   block_count, intermediate_size, hidden_size)) {
      if (silu_fold) {
        RunBlockGemm(ffn_gate_w, ffn_in, d_ffn_gate_, block_count,
                     intermediate_size, hidden_size);
        LaunchBatchedQ8UpSiluFp32(ffn_up_w.data, ffn_in, d_ffn_gate_,
                                  d_ffn_gate_, block_count, intermediate_size,
                                  hidden_size, stream_);
      } else {
        RunBlockGemm(ffn_gate_w, ffn_in, d_ffn_gate_, block_count,
                     intermediate_size, hidden_size);
        if (captured) {
          // The up projection reads nothing the gate projection wrote
          // (the folded route above does, so it is never marked).
          DirectOverlap();
        }
        RunBlockGemm(ffn_up_w, ffn_in, d_ffn_up_, block_count,
                     intermediate_size, hidden_size);
        kernels::LaunchDFlashSiLUMul(d_ffn_gate_, d_ffn_up_,
                                     block_count * intermediate_size, stream_);
      }
    }
    if (!project77(4, layer.ffn_down, nullptr, d_ffn_gate_, d_ffn_down_,
                   block_count, hidden_size, intermediate_size)) {
      RunBlockGemm(ffn_down_w, d_ffn_gate_, d_ffn_down_, block_count,
                   hidden_size, intermediate_size);
    }
    emit("ffn_down", d_ffn_down_, hidden_size);

    const float* next_norm =
        i + 1 < weights.layers.size()
            ? static_cast<const float*>(
                  weights.layers[i + 1].transformer.attn_norm.data)
            : static_cast<const float*>(weights.output_norm.data);
    if (conv_fuse && next_norm != nullptr) {
      kernels::LaunchDFlashConvResidualRMSNorm(
          d_ffn_down_, d_dynamic_coefficients_,
          static_cast<const float*>(dflash_layer.ffn_conv_base.data),
          d_block_hidden_, d_block_hidden_, next_norm, d_block_normed_,
          static_cast<std::uint32_t>(block_count),
          static_cast<std::uint32_t>(hidden_size), df_cfg.conv_kernel_size,
          df_cfg.conv_group_size, 1, weights.config.norm_eps_pre, stream_);
      normed_ready = true;
    } else {
      const float* ffn_residual_in = d_ffn_down_;
      if (df_cfg.has_dynamic_conv) {
        kernels::LaunchDFlashGroupedDynamicConv(
            d_ffn_down_, d_dynamic_coefficients_,
            static_cast<const float*>(dflash_layer.ffn_conv_base.data),
            d_conv_hidden_, block_count, hidden_size, df_cfg.conv_kernel_size,
            df_cfg.conv_group_size, 1, stream_);
        emit("ffn_conv_out", d_conv_hidden_, hidden_size);
        ffn_residual_in = d_conv_hidden_;
      }

      LaunchBatchedResidualAdd(d_block_hidden_, ffn_residual_in,
                               d_block_hidden_, block_count, hidden_size,
                               stream_);
    }
    emit("output", d_block_hidden_, hidden_size);
  }

  if (!normed_ready) {
    LaunchBatchedRMSNorm(d_block_hidden_,
                         static_cast<const float*>(weights.output_norm.data),
                         d_block_normed_, nullptr, block_count, hidden_size,
                         weights.config.norm_eps_pre, stream_);
  }
  TraceTensor(trace, "normalized", d_block_normed_, block_count * hidden_size,
              stream_);
  if (g_dspark_prof.on) {
    HIP_CHECK(hipEventRecord(g_dspark_prof.ev[1], stream_));
  }

  const float* logit_hidden =
      dspark_anchor ? d_block_normed_ : d_block_normed_ + hidden_size;
  // `trimmed`, `use_shortlist` and `use_table` are the route flags
  // ForwardBlock computed for this block (see there for their meaning).
  if (trimmed) {
    if (IsDenseFp5(weights.output.type) ||
        !project77(1, weights.output, nullptr, logit_hidden, d_logits_,
                   draft_count, draft_head_rows_, hidden_size)) {
      RunBlockGemm(weights.output, logit_hidden, d_logits_, draft_count,
                   draft_head_rows_, hidden_size);
    }
    models::QwenTensorRef tail_weight = weights.output;
    const std::size_t tail_offset =
        static_cast<std::size_t>(draft_tail_start_) * draft_row_bytes_;
    tail_weight.data =
        static_cast<const std::uint8_t*>(weights.output.data) + tail_offset;
    tail_weight.num_elements -=
        static_cast<std::size_t>(draft_tail_start_) * hidden_size;
    if (tail_weight.available_bytes !=
        std::numeric_limits<std::size_t>::max()) {
      tail_weight.available_bytes -= tail_offset;
    }
    RunBlockGemm(tail_weight, logit_hidden, d_logits_tail_, draft_count,
                 vocab_size - draft_tail_start_, hidden_size);
    if (use_table) {
      // The request's gathered rare-token rows land slot-major with stride
      // kDFlashDraftTableRows in d_draft_logits_; empty slots keep id -1
      // and are masked by the selection scans.
      models::QwenTensorRef table_weight = weights.output;
      table_weight.data = d_draft_rows_;
      table_weight.num_elements =
          std::size_t{kDFlashDraftTableRows} * hidden_size;
      table_weight.available_bytes =
          std::size_t{kDFlashDraftTableRows} * draft_row_bytes_;
      RunBlockGemm(table_weight, logit_hidden, d_draft_logits_, draft_count,
                   kDFlashDraftTableRows, hidden_size);
    }
  } else {
    if (use_shortlist &&
        weights.output_shortlist.type == core::GgmlType::kQ2_K) {
      kernels::LaunchDFlashQ2KHeadGemvWmma(
          weights.output_shortlist.data, logit_hidden, d_logits_, draft_count,
          static_cast<std::uint32_t>(vocab_size),
          static_cast<std::uint32_t>(hidden_size), d_q2_act_scratch_,
          q2_act_scratch_bytes_, stream_);
    } else {
      RunBlockGemm(use_shortlist ? weights.output_shortlist : weights.output,
                   logit_hidden, d_logits_, draft_count, vocab_size,
                   hidden_size);
    }
  }
  if (head_softcap_ > 0.0F) {
    // A drafter tied to a softcapped target scores its logits through the
    // target's cap (slot-major rows, see the head GEMMs above); the cap is
    // monotone, so the selector scans below keep their greedy choices.
    kernels::LaunchDFlashHeadSoftcap(
        d_logits_,
        static_cast<std::size_t>(draft_count) *
            (trimmed ? draft_head_rows_ : vocab_size),
        head_softcap_, stream_);
    if (trimmed) {
      kernels::LaunchDFlashHeadSoftcap(d_logits_tail_,
                                       static_cast<std::size_t>(draft_count) *
                                           (vocab_size - draft_tail_start_),
                                       head_softcap_, stream_);
    }
    if (use_table) {
      kernels::LaunchDFlashHeadSoftcap(
          d_draft_logits_,
          static_cast<std::size_t>(draft_count) * kDFlashDraftTableRows,
          head_softcap_, stream_);
    }
  }
  TraceTensor(trace, "logits", d_logits_, draft_count * vocab_size, stream_);
  if (g_dspark_prof.on) {
    HIP_CHECK(hipEventRecord(g_dspark_prof.ev[2], stream_));
  }

  // Sampling uniforms were uploaded by ForwardBlock before this enqueue.
  if (df_cfg.has_selector) {
    RunBlockGemm(weights.selector_hidden, logit_hidden, d_selector_hidden_,
                 draft_count, df_cfg.selector_rank, hidden_size);
    TraceTensor(trace, "selector_hidden", d_selector_hidden_,
                draft_count * df_cfg.selector_rank, stream_);
    if (g_dspark_prof.on) {
      HIP_CHECK(hipEventRecord(g_dspark_prof.ev[5], stream_));
    }
    const std::array sequences{kernels::DFlashSelectorSequence{
        draft_count, temperature, df_cfg.selector_softcap, path_share,
        presence84, bias84_}};
    // `selector_p_gate` (SUPERROC_DFLASH_P_MIN, greedy only) is computed
    // by ForwardBlock; see there.
    if (use_shortlist) {
      kernels::LaunchDFlashSelectorShortlistBatch(
          d_logits_, weights.output.data, logit_hidden, d_selector_hidden_,
          weights.selector_predecessor.data, weights.selector_successor.data,
          d_out_token_, d_confidences_, d_ffn_gate_,
          reinterpret_cast<std::uint32_t*>(d_ffn_up_),
          temperature > 0.0F ? d_selector_uniforms_ : nullptr,
          want_candidates ? d_selector_candidate_ids_ : nullptr,
          want_candidate_probabilities ? d_selector_candidate_probabilities_
                                       : nullptr,
          sequences, static_cast<std::uint32_t>(vocab_size),
          static_cast<std::uint32_t>(hidden_size), df_cfg.selector_rank,
          df_cfg.selector_top_k, stream_,
          selector_p_gate ? d_selector_lse_max_ : nullptr,
          selector_p_gate ? d_selector_lse_sum_ : nullptr,
          weights.output_shortlist.type == core::GgmlType::kQ2_K
              ? ShortlistCap(df_cfg.selector_top_k)
              : 0U,
          weights.output_shortlist.type == core::GgmlType::kQ2_K &&
                  RadixShortlistEnabled()
              ? static_cast<void*>(d_radix_scratch_)
              : nullptr,
          weights.output_shortlist.type == core::GgmlType::kQ2_K &&
                  RadixShortlistEnabled()
              ? radix_scratch_bytes_
              : 0U);
    } else {
      // Split selector: same lists and scores, merged for every row in
      // parallel before the sequential steps. It needs the wider partial
      // scratch its smaller scan blocks write; shapes that do not fit it
      // (or its log-sum-exp pairs) keep the unsplit launch below.
      const std::uint32_t merged_blocks =
          kernels::DFlashSelectorMergedPartialBlocks(
              static_cast<std::uint32_t>(vocab_size),
              trimmed ? draft_head_rows_ : 0U, trimmed ? draft_tail_start_ : 0U,
              use_table ? kDFlashDraftTableRows : 0U);
      const std::size_t merged_per_row =
          static_cast<std::size_t>(merged_blocks) * df_cfg.selector_top_k;
      const std::size_t partial_width =
          std::max(intermediate_size,
                   kernels::DFlashSelectorScratchElements(vocab_size));
      // The split scan groups its log-sum-exp chunks differently, so a
      // block that reports whole-vocabulary confidences keeps the old
      // launch and its exact confidence bits.
      const bool use_merged =
          SelectorSplitEnabled() && df_cfg.selector_top_k <= 16U &&
          merged_blocks != 0U && merged_per_row <= partial_width &&
          !selector_p_gate;
      if (use_merged) {
        kernels::LaunchDFlashSelectorBatchMerged(
            d_logits_, d_selector_hidden_, weights.selector_predecessor.data,
            weights.selector_successor.data, d_out_token_, d_confidences_,
            d_ffn_gate_, reinterpret_cast<std::uint32_t*>(d_ffn_up_),
            temperature > 0.0F ? d_selector_uniforms_ : nullptr,
            want_candidates ? d_selector_candidate_ids_ : nullptr,
            want_candidate_probabilities ? d_selector_candidate_probabilities_
                                         : nullptr,
            sequences, vocab_size, df_cfg.selector_rank, df_cfg.selector_top_k,
            stream_, trimmed ? draft_head_rows_ : 0U,
            trimmed ? d_logits_tail_ : nullptr,
            trimmed ? draft_tail_start_ : 0U,
            selector_p_gate ? d_selector_lse_max_ : nullptr,
            selector_p_gate ? d_selector_lse_sum_ : nullptr,
            use_table ? d_draft_logits_ : nullptr,
            use_table ? d_draft_ids_ : nullptr,
            use_table ? kDFlashDraftTableRows : 0U);
      } else {
        kernels::LaunchDFlashSelectorBatch(
            d_logits_, d_selector_hidden_, weights.selector_predecessor.data,
            weights.selector_successor.data, d_out_token_, d_confidences_,
            d_ffn_gate_, reinterpret_cast<std::uint32_t*>(d_ffn_up_),
            temperature > 0.0F ? d_selector_uniforms_ : nullptr,
            want_candidates ? d_selector_candidate_ids_ : nullptr,
            want_candidate_probabilities ? d_selector_candidate_probabilities_
                                         : nullptr,
            sequences, vocab_size, df_cfg.selector_rank, df_cfg.selector_top_k,
            stream_, trimmed ? draft_head_rows_ : 0U,
            trimmed ? d_logits_tail_ : nullptr,
            trimmed ? draft_tail_start_ : 0U,
            selector_p_gate ? d_selector_lse_max_ : nullptr,
            selector_p_gate ? d_selector_lse_sum_ : nullptr,
            use_table ? d_draft_logits_ : nullptr,
            use_table ? d_draft_ids_ : nullptr,
            use_table ? kDFlashDraftTableRows : 0U);
      }
    }
  } else {
    if (g_dspark_prof.on) {
      HIP_CHECK(hipEventRecord(g_dspark_prof.ev[5], stream_));
    }
    const float slot_temperature =
        df_cfg.sample_from_anchor ? temperature : 0.0F;
    const float* markov_hidden =
        dspark_anchor ? d_block_normed_ : d_block_normed_ + hidden_size;
    {
      const float p_min = df_cfg.has_confidence_head
                              ? DsparkEnvFloat("SUPERROC_DSPARK_CONF_MIN", 0.5F)
                              : 0.0F;
      std::uint32_t kept = 0;
      for (std::uint32_t slot = 0; slot < draft_count; ++slot) {
        kernels::LaunchDSparkMarkovSelect(
            d_logits_ + static_cast<std::size_t>(slot) *
                            (trimmed ? draft_head_rows_ : vocab_size),
            trimmed ? draft_head_rows_ : 0U, trimmed ? draft_tail_start_ : 0U,
            trimmed ? d_logits_tail_ + static_cast<std::size_t>(slot) *
                                           (vocab_size - draft_tail_start_)
                    : nullptr,
            markov_hidden + slot * hidden_size, weights.markov_w1.data,
            weights.markov_w2.data,
            weights.conf_proj.empty()
                ? nullptr
                : static_cast<const float*>(weights.conf_proj.data),
            weights.conf_proj_bias.empty()
                ? nullptr
                : static_cast<const float*>(weights.conf_proj_bias.data),
            d_out_token_ + slot, d_confidences_ + slot, d_ffn_gate_,
            reinterpret_cast<std::uint32_t*>(d_ffn_up_),
            slot_temperature > 0.0F ? d_selector_uniforms_ + slot : nullptr,
            want_candidates
                ? d_selector_candidate_ids_ +
                      static_cast<std::size_t>(slot) * df_cfg.selector_top_k
                : nullptr,
            want_candidate_probabilities
                ? d_selector_candidate_probabilities_ +
                      static_cast<std::size_t>(slot) * df_cfg.selector_top_k
                : nullptr,
            1, static_cast<std::uint32_t>(vocab_size),
            static_cast<std::uint32_t>(hidden_size), df_cfg.markov_rank,
            df_cfg.selector_top_k, slot_temperature, stream_,
            use_table ? d_draft_logits_ + static_cast<std::size_t>(slot) *
                                              kDFlashDraftTableRows
                      : nullptr,
            use_table ? d_draft_ids_ : nullptr,
            use_table ? kDFlashDraftTableRows : 0U);
        ++kept;
        if (p_min > 0.0F) {
          float slot_conf = 1.0F;
          HIP_CHECK(hipMemcpyAsync(&slot_conf, d_confidences_ + slot,
                                   sizeof(float), hipMemcpyDeviceToHost,
                                   stream_));
          HIP_CHECK(hipStreamSynchronize(stream_));
          if (slot_conf < p_min) {
            --kept;
            break;
          }
        }
      }
      draft_count = kept;
    }
  }
  publish_enqueued_ = (captured || PublishDraftsEnabled()) &&
                      d_publish_ != nullptr && draft_count != 0U;
  if (publish_enqueued_) {
    kernels::LaunchDFlashPublishDrafts(
        d_out_token_, d_confidences_,
        want_candidates ? d_selector_candidate_ids_ : nullptr,
        want_candidate_probabilities ? d_selector_candidate_probabilities_
                                     : nullptr,
        d_publish_, draft_count, df_cfg.selector_top_k,
        static_cast<std::uint32_t>(df_cfg.block_size), stream_);
  }
  return draft_count;
}

std::uint32_t QwenDFlashGpuExecutor::EnqueueBlock(
    std::uint32_t block_count, std::uint32_t draft_count,
    std::uint32_t current_pos, float temperature, bool dspark_anchor,
    bool trimmed, bool use_shortlist, bool use_table, bool selector_p_gate,
    bool want_candidates, bool want_candidate_probabilities, bool path_share,
    const std::uint32_t* presence84, const DFlashTrace& trace) {
  draft_settle_ = 0;
  publish_enqueued_ = false;
  const auto& weights = model_->GetWeights();
  const auto& cfg = model_->GetConfig();
  const auto& df_cfg = model_->GetDFlashConfig();
  const auto bits_of = [](float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<std::uint64_t>(bits);
  };
  const DraftProgramKey key{block_count,
                            draft_count,
                            dspark_anchor ? 1U : 0U,
                            trimmed ? 1U : 0U,
                            selector_p_gate ? 1U : 0U,
                            want_candidates ? 1U : 0U,
                            want_candidate_probabilities ? 1U : 0U,
                            path_share ? 1U : 0U,
                            presence84 != nullptr ? 1U : 0U,
                            bits_of(bias84_),
                            bits_of(temperature),
                            bits_of(head_softcap_),
                            draft_head_rows_,
                            draft_tail_start_};
  // Values that change per pass and are baked into a captured launch
  // keep that shape on the launched route: the shortlist route's radix
  // clear, the per-request table, any trace or profile event, a fused
  // projection callback, and attention shapes the device-position form
  // cannot serve. The position itself is not one of them; it is read
  // from d_current_pos_ on every replay.
  const bool can_capture =
      DirectDraftEnabled() && DirectProgram::Mode() != 0 &&
      d_current_pos_ != nullptr && d_publish_ != nullptr &&
      df_cfg.has_selector && trimmed && !use_shortlist && !use_table &&
      !trace && draft77_mode_ == 0 && draft77_op_ == nullptr &&
      !BenchSkipDflashAttn() && !BenchSkipDflashGemm() && !g_dspark_prof.on &&
      weights.embedding_norm.empty() && cfg.head_dim >= 4 &&
      cfg.head_dim % 4 == 0 && cfg.head_dim <= 256 &&
      kernels::DFlashAttentionDevicePosFits(
          block_count, df_cfg.sliding_window,
          static_cast<std::uint32_t>(cfg.num_attention_heads),
          static_cast<std::uint32_t>(cfg.num_key_value_heads),
          static_cast<std::uint32_t>(cfg.head_dim)) &&
      draft_program_failed_.count(key) == 0;
  if (!can_capture) {
    return EnqueueBlockLaunched(
        block_count, draft_count, current_pos, temperature, dspark_anchor,
        trimmed, use_shortlist, use_table, selector_p_gate, want_candidates,
        want_candidate_probabilities, path_share, presence84, trace, false);
  }

  const auto launch_program = [&](DraftProgram& program) {
    // The direct queue does not order against the draft stream: every
    // upload and injection queued there lands first.
    HIP_CHECK(hipMemcpyAsync(d_current_pos_, &current_pos, sizeof(current_pos),
                             hipMemcpyHostToDevice, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
    if (program.direct != nullptr && [&] {
          std::string error;
          return program.direct->Launch(&error);
        }()) {
      active_direct_ = program.direct;
      draft_settle_ = 2;
    } else {
      HIP_CHECK(hipGraphLaunch(program.exec, stream_));
      draft_settle_ = 1;
    }
    publish_enqueued_ = true;
  };

  if (const auto found = draft_programs_.find(key);
      found != draft_programs_.end()) {
    launch_program(found->second);
    return found->second.draft_count;
  }
  if (draft_programs_.size() >= 16) {
    return EnqueueBlockLaunched(
        block_count, draft_count, current_pos, temperature, dspark_anchor,
        trimmed, use_shortlist, use_table, selector_p_gate, want_candidates,
        want_candidate_probabilities, path_share, presence84, trace, false);
  }

  HIP_CHECK(hipStreamSynchronize(stream_));
  HIP_CHECK(hipMemcpyAsync(d_current_pos_, &current_pos, sizeof(current_pos),
                           hipMemcpyHostToDevice, stream_));
  HIP_CHECK(hipStreamSynchronize(stream_));
  hipGraph_t graph = nullptr;
  if (hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal) !=
      hipSuccess) {
    draft_program_failed_.insert(key);
    return EnqueueBlockLaunched(
        block_count, draft_count, current_pos, temperature, dspark_anchor,
        trimmed, use_shortlist, use_table, selector_p_gate, want_candidates,
        want_candidate_probabilities, path_share, presence84, trace, false);
  }
  std::uint32_t captured_count = 0;
  bool captured_ok = true;
  {
    const DirectNotes notes(stream_);
    try {
      captured_count = EnqueueBlockLaunched(
          block_count, draft_count, current_pos, temperature, dspark_anchor,
          trimmed, use_shortlist, use_table, selector_p_gate, want_candidates,
          want_candidate_probabilities, path_share, presence84, trace, true);
    } catch (...) {
      captured_ok = false;
    }
    if (hipStreamEndCapture(stream_, &graph) != hipSuccess) {
      captured_ok = false;
    }
    if (captured_ok && graph != nullptr) {
      DraftProgram program;
      program.draft_count = captured_count;
      const bool grouped = GroupsGraphs();
      GraphGroups found;
      std::string why_not;
      if (grouped && !GroupGraph(graph, notes, stream_, &found, &why_not)) {
        std::fprintf(stderr, "GRAPH_GROUPS draft stays a chain: %s\n",
                     why_not.c_str());
        captured_ok = found.launches == 0;
      }
      if (!captured_ok || hipGraphInstantiate(&program.exec, graph, nullptr,
                                              nullptr, 0) != hipSuccess) {
        captured_ok = false;
      } else if (!grouped) {
        std::string why;
        program.direct = DirectProgram::Build(graph, notes, stream_, &why);
        if (program.direct == nullptr) {
          (void)hipGraphExecDestroy(program.exec);
          captured_ok = false;
        }
      }
      if (captured_ok) {
        auto stored = draft_programs_.emplace(key, std::move(program)).first;
        (void)hipGraphDestroy(graph);
        launch_program(stored->second);
        return captured_count;
      }
    }
  }
  if (graph != nullptr) {
    (void)hipGraphDestroy(graph);
  }
  draft_program_failed_.insert(key);
  return EnqueueBlockLaunched(
      block_count, draft_count, current_pos, temperature, dspark_anchor,
      trimmed, use_shortlist, use_table, selector_p_gate, want_candidates,
      want_candidate_probabilities, path_share, presence84, trace, false);
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
