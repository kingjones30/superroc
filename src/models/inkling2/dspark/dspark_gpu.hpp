#ifndef SUPERROC_MODELS_INKLING2_DSPARK_DSPARK_GPU_HPP_
#define SUPERROC_MODELS_INKLING2_DSPARK_DSPARK_GPU_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
#endif

#include "src/models/inkling2/dspark/dspark_forward.hpp"

namespace superroc::models {

/// One Q8_0 product inside the draft block. `ms` is the mean hipEvent gap.
/// `bytes` is the weight payload of one call. `gbps` is `bytes / ms`.
struct InkDsparkGemmStat {
  char name[24] = {};
  std::int32_t m = 0;
  std::int32_t n = 0;
  std::int32_t k = 0;
  double bytes = 0;
  double ms = 0;
  double gbps = 0;
};

/// Means, in milliseconds, of the hipEvent groups inside the draft block.
struct InkDsparkGpuTimes {
  double embed_mask_ms = 0;
  double proj_ms[3] = {};
  double attn_ms[3] = {};
  double oproj_ms[3] = {};
  double ffn_ms[3] = {};
  double out_norm_ms = 0;
  double head_ms = 0;
  double markov_ms = 0;
  double corr_ms = 0;
  double top_ms = 0;
  double block_ms = 0;
  double tap_fusion_ms = 0;
  std::uint32_t blocks = 0;
  std::uint32_t injects = 0;
};

/// Device forward of one Inkling DSpark block. Same inject and draft contract
/// as InkDsparkSession. Weights are copied to the device once. KV lives on the
/// device and Reset() drops it between sequences.
class InkDsparkGpuSession {
public:
  InkDsparkGpuSession(const InkDsparkWeights& draft,
                      const InkDsparkTargetHead& head);
  ~InkDsparkGpuSession();

  InkDsparkGpuSession(const InkDsparkGpuSession&) = delete;
  InkDsparkGpuSession& operator=(const InkDsparkGpuSession&) = delete;

  void Reset();

  /// Advances the injected position to `position` without injecting the
  /// skipped rows (serve cold restore / prompt-window skip).
  /// Skipped context K/V rows are zeroed so later attention
  /// reads defined values; the next Inject must be at `position`. Fails
  /// when `position` is behind the injected count or past max_positions().
  [[nodiscard]] bool SkipTo(std::uint32_t position,
                            std::string* error_msg = nullptr);

  /// Rewinds the injected position to `position` without touching the rows
  /// below it: the device cache keeps every row it holds, the anchor ring
  /// drops entries above `position`, and the next Inject must be at
  /// `position`. Fails when `position` is past the injected count. Only
  /// rewinds over rows the caller re-injects before any later draft reads
  /// them.
  [[nodiscard]] bool RewindTo(std::uint32_t position,
                              std::string* error_msg = nullptr);

  /// Positions injected so far; the next Inject position.
  [[nodiscard]] std::uint32_t injected() const noexcept;

  /// Absolute positions the device context cache can hold. Inject fails at
  /// or past this count.
  [[nodiscard]] std::uint32_t max_positions() const noexcept;

  /// True when Q8_0 and BF16 products use a sequential dot that follows the
  /// host quant::Dot loop. False uses the chassis small-batch GEMM launchers.
  [[nodiscard]] bool exact_dot() const noexcept;

  [[nodiscard]] bool Inject(std::uint32_t position, const float* taps,
                            float* anchor_sum,
                            std::string* error_msg = nullptr);

  /// Batched inject of `n` consecutive rows starting at `first`
  /// (`host_rows` is `n * 4 * hidden` floats). Same committed-position
  /// contract as Inject; the cache and anchor ring end up identical to `n`
  /// Inject calls. `first` must equal injected().
  [[nodiscard]] bool InjectRows(std::uint32_t first, std::uint32_t n,
                                const float* host_rows,
                                std::string* error_msg = nullptr);

  /// Device-drafter-round batched inject of device rows (`dev_rows` is `n * 4 *
  /// hidden` floats on the device, already complete). Same contract and kernels
  /// as InjectRows with a D2D staging copy and no host wait.
  [[nodiscard]] bool InjectDeviceRows(std::uint32_t first, std::uint32_t n,
                                      const float* dev_rows,
                                      std::string* error_msg = nullptr);

  /// The stream every inject and draft call is queued on (the device drafter
  /// round stages its pending rows on this stream).
  [[nodiscard]] hipStream_t DraftStream() const noexcept;

  /// `logits`, when non-null, is `n_new * vocab_unpadded` host floats.
  /// `gpu_seconds` is the device time of the block, excluding the host copy.
  /// Group times land in CopyTimes().
  /// `pmin_floor`, when positive, arms the device early-stop of the recurrent
  /// links: the first link whose argmax probability falls clearly below the
  /// floor sets a device flag and every later link kernel returns at once.
  /// Zero keeps today's path exactly; the sampled and width-auto paths never
  /// arm it.
  [[nodiscard]] bool DraftBlock(std::uint32_t pos0, std::uint32_t id_last,
                                std::uint32_t n_new, std::uint32_t* ids,
                                InkDsparkBlockStats* stats, float* logits,
                                double* gpu_seconds,
                                std::string* error_msg = nullptr,
                                float* pmax_host_or_null = nullptr,
                                float pmin_floor = 0.0F);

  /// Runs ONE link of the recurrent chain with `id_prev` as that link's
  /// previous token, and writes that link's soft-capped logit row (one
  /// `vocab_unpadded` host float, exactly the row the chained argmax path
  /// uses) to `logits_out`. `link == 0` prepares the block prefix with
  /// `id_prev` as the anchor; later links continue the same prepared block
  /// and must arrive in order. Any Inject, SkipTo, Reset, or DraftBlock
  /// drops the prepared block. The argmax path is untouched when this mode
  /// is not used.
  [[nodiscard]] bool DraftLink(std::uint32_t pos, std::uint32_t id_prev,
                               std::uint32_t link, float* logits_out,
                               std::string* error_msg = nullptr);

  [[nodiscard]] bool DraftSampledDevice(
      std::uint32_t pos, std::uint32_t id_prev, std::uint32_t count,
      float temperature, const float* uniforms_host, std::uint32_t top_k,
      std::uint32_t* tokens_out, std::uint32_t* ids_out, float* probs_out,
      std::string* error_msg = nullptr);

  /// Shortlist head (SUPERROC_INK_DSPARK_SHORTLIST=1): rows the device
  /// reports are shortlist-width, and ids are already real token ids. The
  /// host per-link path draws over short indexes and maps them with
  /// ShortlistHost(); null when the switch is off.
  [[nodiscard]] bool shortlist() const noexcept;
  [[nodiscard]] std::uint32_t logit_row_width() const noexcept;
  [[nodiscard]] const std::uint32_t* shortlist_host() const noexcept;

  /// Means over every Inject and DraftBlock since this session was built.
  /// Group times are hipEvent gaps on the draft stream. They exclude the
  /// host copy of ids and logits. `tap_fusion_ms` is the inject, not part of
  /// `block_ms`.
  void CopyTimes(InkDsparkGpuTimes* out) const;

  /// Test hook (dspark_gpu.hip): copies layer `layer`'s (0..2) device K and V
  /// caches into `k_host` / `v_host`, sized to max_positions() * 1024 floats
  /// each. Lets the inject test compare the GEMM prime's cache against
  /// per-row Inject when the two are numerically close, not bit-identical.
  [[nodiscard]] bool CopyKvCacheForTest(std::uint32_t layer,
                                        std::vector<float>* k_host,
                                        std::vector<float>* v_host,
                                        std::string* error_msg = nullptr) const;

  /// True when the output matrix is read once per block. The correction is
  /// a 256-wide basis built at load. `SUPERROC_INK_GPU_FOLD=0` keeps the
  /// per-link output product.
  [[nodiscard]] bool folded_head() const noexcept;

  /// True when the correction basis is stored BF16.
  /// `SUPERROC_INK_GPU_BASIS=bf16` selects that store.
  [[nodiscard]] bool basis_bf16() const noexcept;

  /// `fp32`, `bf16`, `f16`, `q8` (scale per 32), or `q8row` (one scale per
  /// row). `SUPERROC_INK_GPU_BASIS` selects it. The default is `fp32`.
  [[nodiscard]] const char* basis_name() const noexcept;

  /// Bytes of one basis read. FP32 is `256 * vocab * 4`.
  [[nodiscard]] std::uint64_t basis_bytes() const noexcept;

  /// `fp32` keeps LaunchBatchedQuantGEMMFp32. `wmma` is
  /// LaunchBatchedQuantGEMMPreQuantized (gemm.hpp:259) after an FP32 Q8_1
  /// quantize. `wrap` is LaunchBatchedQuantGEMM (gemm.hpp:182) on a BF16
  /// activation, which that launcher then quantizes to Q8_1. `tile` is
  /// LaunchBatchedQuantGEMMBf16 (gemm.hpp:190): one launch, eight rows, BF16
  /// activation, no Q8_1 quantize. `tileffn` uses that launcher only for
  /// gate, up, and down. `SUPERROC_INK_GPU_GEMM` selects it. The default is
  /// `fp32`.
  [[nodiscard]] const char* gemm_name() const noexcept;

  /// Per-call means for the draft-block Q8 products. `count` is set to the
  /// number of rows written, at most 24.
  void CopyGemmStats(InkDsparkGemmStat* rows, int* count) const;

  /// Device time to build the correction basis. Zero when the head is not
  /// folded.
  [[nodiscard]] double basis_seconds() const noexcept;

  /// True when the seven recurrent links run as one cooperative kernel.
  /// `SUPERROC_INK_GPU_FUSE=0` keeps the per-link launches.
  /// `SUPERROC_INK_GPU_GRAPH=0` skips capture of the unfused 8-row block.
  /// The default captures that block once and replays it.
  [[nodiscard]] bool fused_head() const noexcept;

private:
  struct Device;
  std::unique_ptr<Device> dev_;
};

// confidence gate. Keeps the draft rows before the first low-confidence
// row: the count to keep is the first index with pmax[i] < p_min, at least 1
// (a below-floor first row still keeps one token so the step makes progress);
// when no row is below the floor the whole block is kept.
[[nodiscard]] inline std::uint32_t InkDsparkPminKeepCount(const float* pmax,
                                                          std::uint32_t count,
                                                          float p_min) {
  for (std::uint32_t i = 0; i < count; ++i) {
    if (pmax[i] < p_min) {
      return i == 0 ? 1 : i;
    }
  }
  return count;
}

// Test hook (dspark_gpu.hip): runs the argmax-probability kernel over
// host logits/ids on the device and writes one float per row back.
// Returns false with *error_msg on HIP failure.
[[nodiscard]] bool DsparkPmaxForTest(const float* logits_host,
                                     const std::uint32_t* ids_host,
                                     float* pmax_host_out, int n_rows,
                                     int vocab,
                                     std::string* error_msg = nullptr);

// Test hook (dspark_gpu.hip): runs the fused argmax-plus-probability path
// over host logits on the device: one id and one probability per row plus
// the stop flag after the last row for the given floor. The id must equal
// the host argmax exactly; the probability only needs reference tolerance
// (its summation order differs from DsparkPmaxForTest by construction).
// Returns false with *error_msg on HIP failure.
[[nodiscard]] bool DsparkArgmaxPmaxForTest(const float* logits_host, int n_rows,
                                           int vocab, float floor,
                                           std::uint32_t* ids_host_out,
                                           float* pmax_host_out,
                                           int* stop_host_out,
                                           std::string* error_msg = nullptr);

}  // namespace superroc::models

#endif  // SUPERROC_MODELS_INKLING2_DSPARK_DSPARK_GPU_HPP_
