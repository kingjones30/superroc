#ifndef SUPERROC_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_DEVICE_MODEL_HPP_
#define SUPERROC_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_DEVICE_MODEL_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen38_flash_next/draft_vocab.hpp"
#include "src/models/qwen38_flash_next/weights.hpp"

namespace superroc::models::qwen38_flash_next::rocm {

// The load-site gate for a Q6_K tensor reaching
// copy_embedding, by role. Only an LM head consumed by Executor::Dense
// (the trunk's output.weight or the sidecar's own output.weight) stays
// quantized on device, and only when the GEMV can read it (K a multiple
// of 256); every token_embd expands to F32 exactly as before.
// q6k_allowed is LfxQ6KHead() (the LFX_Q6K_HEAD env switch).
[[nodiscard]] inline bool LfxKeepQ6KHead(core::GgmlType type,
                                         std::uint64_t cols, bool is_head,
                                         bool q6k_allowed) {
  return is_head && q6k_allowed && type == core::GgmlType::kQ6_K &&
         cols % 256 == 0;
}

/// One weight resident in device memory, still in its GGUF encoding.
struct DeviceTensor {
  void* data{nullptr};
  core::GgmlType type{core::GgmlType::kF32};
  std::uint32_t cols{0};
  std::uint32_t rows{0};
  std::uint32_t experts{1};
  /// Rows per group after superroc_fp4_group_rows; 1 is row-major.
  std::uint32_t row_group{1};
  bool packed16{false};

  [[nodiscard]] bool empty() const noexcept { return data == nullptr; }
  [[nodiscard]] const float* f32() const noexcept {
    return static_cast<const float*>(data);
  }
};

struct DeviceMixer {
  DeviceTensor norm;
  DeviceTensor down;
  DeviceTensor up;
  DeviceTensor inject;
  const void* down48{nullptr};
  const void* down91{nullptr};
  const void* up48{nullptr};
  const void* up56{nullptr};
  const void* up62{nullptr};
  const void* inject85{nullptr};
};

struct DeviceLayer {
  bool linear{false};
  DeviceMixer hc_attn;
  DeviceMixer hc_ffn;

  DeviceTensor ssm_qkv, ssm_gate, ssm_conv1d, ssm_dt, ssm_a, ssm_norm, ssm_out;
  /// qkv and gate rows stacked ([hidden -> conv channels + value dim]) when
  /// both are Q8_0; then ssm_qkv/ssm_gate are empty.
  DeviceTensor ssm_in;
  /// Optional Qwen4 FP4 verification view. ssm_qkv and ssm_gate remain
  /// valid views into the same allocation for prefill and batched serving.
  DeviceTensor ssm_verify;
  /// Optional FAST QKV/gate copy for the dense verification kernel only.
  const void* dense69{nullptr};
  const void* ssm78{nullptr};
  const void* out69{nullptr};
  const void* down91{nullptr};
  const void* dense47{nullptr};
  const void* ssm48{nullptr};
  const void* q48{nullptr};
  const void* out48{nullptr};
  const void* k48{nullptr};
  const void* v48{nullptr};
  /// alpha and beta rows stacked: [hidden -> 2 * v_heads] F16.
  DeviceTensor ssm_alpha_beta;
  DeviceTensor attn_q, attn_k, attn_v, attn_out, attn_q_norm, attn_k_norm,
      indexer_q, indexer_k, indexer_q_norm, indexer_k_norm;
  /// [q|gate ; k ; v] rows stacked when all are Q8_0; then attn_q/k/v are
  /// empty.
  DeviceTensor attn_qkv;
  DeviceTensor ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv,
      ple_conv1d;
  /// Router rows followed by the shared-expert gate row:
  /// [hidden -> num_experts + 1] F16.
  DeviceTensor router;
  /// Optional read-only tile copy, populated after trunk row grouping.
  void* pair74{nullptr};
  void* down74{nullptr};
  void* gu48{nullptr};
  // Extra code-plane / scale-plane views. Original grouped tensors remain
  // authoritative for prefill, MTP and unsupported verification widths.
  const void* gate129{nullptr};
  const void* up129{nullptr};
  const void* down129{nullptr};
  DeviceTensor ffn_gate_exps, ffn_up_exps, ffn_down_exps, shexp_gate, shexp_up,
      shexp_down;
  // Two levels of experts: the low stacks, uploaded like the high stacks
  // above. Empty without a place tensor.
  DeviceTensor ffn_gate_low, ffn_up_low, ffn_down_low;
  // One stack slot per model expert: place_high[e] is the high-stack index
  // of expert e (SUPERROC_FP4_NO_EXPERT for a low expert), place_low[e]
  // the low-stack index (-1 - place, SUPERROC_FP4_NO_EXPERT for a high
  // expert). Null without a place tensor; owned like the other device
  // memory of the layer.
  std::int32_t* exps_place_high{nullptr};
  std::int32_t* exps_place_low{nullptr};
  DeviceTensor nextn_enorm, nextn_hnorm, nextn_fc_embedding, nextn_fc_hidden;
  DeviceMixer nextn_head;
};

/// The trunk (and optionally the MTP draft block) uploaded to the GPU. The
/// n-gram table is never uploaded: it is read from disk per token.
class DeviceModel {
public:
  ~DeviceModel();
  DeviceModel(const DeviceModel&) = delete;
  DeviceModel& operator=(const DeviceModel&) = delete;

  /// Streams tensors from the same open files used to bind their metadata.
  [[nodiscard]] static std::unique_ptr<DeviceModel> Upload(
      const ModelWeights& weights, const core::GgufReader& reader,
      const MtpWeights* mtp, const core::GgufReader* mtp_reader,
      std::string* error_msg = nullptr, bool keep_file_cached = false);

  const Config& config() const noexcept { return config_; }
  const DeviceTensor& token_embd() const noexcept { return token_embd_; }
  const DeviceTensor& output() const noexcept { return output_; }
  /// The leading draft_head() rows the MTP draft head scores in place (see
  /// draft_vocab.hpp); empty when the draft projects the full vocabulary.
  const DeviceTensor& draft_output() const noexcept { return draft_output_; }
  /// The head every draft read projects through: the trunk head, or the MTP
  /// file's own output.weight when that is smaller (DraftsReadSidecar).
  /// Verify and prefill logits always read output().
  const DeviceTensor& draft_head() const noexcept {
    return drafts_read_sidecar_ ? mtp_output_ : output_;
  }
  [[nodiscard]] bool drafts_read_sidecar() const noexcept {
    return drafts_read_sidecar_;
  }
  /// Special tokens above the prefix: the first rows of each session's
  /// draft table.
  std::span<const std::int32_t> draft_specials() const noexcept {
    return draft_specials_;
  }
  /// Bytes of one output() row on the device (F32 after a host expand).
  std::size_t output_row_bytes() const noexcept { return output_row_bytes_; }
  /// Bytes of one draft_head() row on the device. Rows of a session's draft
  /// table are copies of draft_head() rows, so they use this size.
  std::size_t draft_row_bytes() const noexcept { return draft_row_bytes_; }
  /// Drafts score output() rows [0, prefix_rows) in place plus a
  /// per-session table that starts with `specials`. Draft proposals only
  /// steer speculation: the target still verifies every token, so greedy
  /// text is unchanged. Sampled text can differ: a smaller head changes
  /// acceptance, and so the later random draws.
  [[nodiscard]] bool SetDraftVocab(std::uint32_t prefix_rows,
                                   std::vector<std::int32_t> specials,
                                   std::string* error_msg);
  const DeviceMixer& hc_head() const noexcept { return hc_head_; }
  const std::vector<DeviceLayer>& layers() const noexcept { return layers_; }
  [[nodiscard]] bool has_mtp() const noexcept { return has_mtp_; }
  const DeviceLayer& mtp() const noexcept { return mtp_; }
  /// Empty unless the sidecar carries its own table (ROC MTP). The stock
  /// sidecar borrows token_embd() / output().
  const DeviceTensor& mtp_token_embd() const noexcept {
    return mtp_token_embd_;
  }
  const DeviceTensor& mtp_output() const noexcept { return mtp_output_; }
  /// The sidecar's compact draft head (compact_head.hpp); empty unless
  /// SUPERROC_FN_COMPACT_HEAD=1 and the sidecar carries it.
  const DeviceTensor& compact_proj() const noexcept { return compact_proj_; }
  const DeviceTensor& compact_head() const noexcept { return compact_head_; }
  [[nodiscard]] std::size_t resident_bytes() const noexcept { return bytes_; }
  /// Widest K a prompt route of the target reads as F16 rows. It does not
  /// depend on the drafter's file (staging_limits.hpp).
  [[nodiscard]] std::size_t max_half_cols() const noexcept {
    return max_half_cols_;
  }
  /// Widest K among the BF16/F16 matrices, the drafter's included: the row
  /// width of the F16 staging buffer.
  [[nodiscard]] std::size_t half_buffer_cols() const noexcept {
    return half_buffer_cols_;
  }
  /// Widest K among the Q8_0 matrices (decode activation quantization).
  [[nodiscard]] std::size_t max_q8_cols() const noexcept {
    return max_q8_cols_;
  }

private:
  DeviceModel() = default;

  Config config_;
  DeviceTensor token_embd_;
  DeviceTensor output_;
  std::size_t output_row_bytes_{0};
  DeviceTensor draft_output_;
  std::size_t draft_row_bytes_{0};
  std::vector<std::int32_t> draft_specials_;
  DeviceMixer hc_head_;
  std::vector<DeviceLayer> layers_;
  DeviceLayer mtp_;
  DeviceTensor mtp_token_embd_;
  DeviceTensor mtp_output_;
  bool drafts_read_sidecar_{false};
  DeviceTensor compact_proj_;
  DeviceTensor compact_head_;
  bool has_mtp_{false};
  std::vector<void*> allocations_;
  std::size_t bytes_{0};
  std::size_t max_half_cols_{1};
  std::size_t half_buffer_cols_{1};
  std::size_t max_q8_cols_{32};
};

}  // namespace superroc::models::qwen38_flash_next::rocm

#endif  // SUPERROC_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_DEVICE_MODEL_HPP_
