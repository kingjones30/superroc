#ifndef SUPERROC_MODELS_INKLING2_DSPARK_DSPARK_FORWARD_HPP_
#define SUPERROC_MODELS_INKLING2_DSPARK_DSPARK_FORWARD_HPP_

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "src/models/inkling2/dspark/dspark_weights.hpp"

namespace superroc::models {

/// One committed target position. `taps` is 4 * hidden floats, visit order
/// 5, 23, 41, then the final norm (tap 48).
struct InkDsparkTapRecord {
  std::uint32_t token_id = 0;
  std::vector<float> taps;
};

/// Tap recording. Little-endian: magic u32 'INKT', version u32 = 1, n_pos u32,
/// hidden u32, n_taps u32, then n_pos records of {u32 token_id, float taps[]}.
[[nodiscard]] bool LoadInkDsparkTapFile(const std::filesystem::path& path,
                                        std::uint32_t expect_hidden,
                                        std::uint32_t expect_taps,
                                        std::vector<InkDsparkTapRecord>* out,
                                        std::string* error_msg = nullptr);

struct InkDsparkBlockStats {
  /// Sum of layer-0 query row 0, before the Q norm. A zero here means the
  /// token projection did not run.
  float q0_sum = 0;
  /// Sum of output-normed backbone row 1, the first mask row the head reads.
  float hidden_row1_sum = 0;
  /// Softcapped logit of the first proposed id.
  float first_logit = 0;
  std::uint32_t first_id = 0;
};

/// Host forward of the 3-layer block. Weights and the target head are borrowed
/// and must outlive the session. KV grows by one position per Inject. A block
/// always runs 8 rows (anchor + 7 masks) and the head reads the first `n_new`
/// mask rows, n_new in 1..7.
class InkDsparkSession {
public:
  InkDsparkSession(const InkDsparkWeights& draft,
                   const InkDsparkTargetHead& head);

  /// Mix taps [5, 23, 41, 48], write this layer's context K/V, and store the
  /// anchor feature in the 9-slot ring at `position % 9`.
  [[nodiscard]] bool Inject(std::uint32_t position, const float* taps,
                            float* anchor_sum,
                            std::string* error_msg = nullptr);

  /// Draft at `pos0`. Requires Inject(pos0 - 1) so the ring row is tagged.
  /// Writes `n_new` greedy ids. Tie break is the lowest id. When `logits` is
  /// non-null it receives `n_new * vocab_unpadded` softcapped logits, one row
  /// per proposed id, in proposal order.
  [[nodiscard]] bool DraftBlock(std::uint32_t pos0, std::uint32_t id_last,
                                std::uint32_t n_new, std::uint32_t* ids,
                                InkDsparkBlockStats* stats,
                                std::string* error_msg = nullptr,
                                float* logits = nullptr);

  [[nodiscard]] std::uint32_t injected() const noexcept { return n_pos_; }

private:
  const InkDsparkWeights& draft_;
  const InkDsparkTargetHead& head_;
  std::uint32_t n_pos_ = 0;
  std::vector<float> anchor_;
  std::vector<std::uint32_t> anchor_tag_;
  std::vector<std::vector<float>> cache_k_;
  std::vector<std::vector<float>> cache_v_;
  std::vector<float> hidden_;
  std::vector<float> normed_;
  std::vector<float> query_;
  std::vector<float> key_;
  std::vector<float> value_;
  std::vector<float> attn_;
  std::vector<float> proj_;
  std::vector<float> gate_;
  std::vector<float> up_;
  std::vector<float> mix_;
  std::vector<float> state_;
  std::vector<float> state_next_;
  std::vector<float> prev_embd_;
  std::vector<float> joint_;
  std::vector<float> y_;
  std::vector<float> corr_;
  std::vector<float> scores_;
};

}  // namespace superroc::models

#endif  // SUPERROC_MODELS_INKLING2_DSPARK_DSPARK_FORWARD_HPP_
