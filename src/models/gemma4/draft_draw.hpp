// Sampled MTP proposals for Gemma 4 (CPU only).
//
// A sampled request draws each drafted token from the drafter's distribution
// q (the top 16 of the scored row at the request temperature) and the verify
// keeps it with probability min(1, p/q), else a residual draw. Greedy
// requests never reach this file.

#ifndef SUPERROC_MODELS_GEMMA4_DRAFT_DRAW_HPP_
#define SUPERROC_MODELS_GEMMA4_DRAFT_DRAW_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "src/core/env.hpp"
#include "src/core/sampling.hpp"
#include "src/models/qwen/hip/mtp/mtp_sampled_row.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace superroc::models::gemma4 {

/// One drawn proposal: the drawn token, the distribution it was drawn from
/// (top-16 ids with their probabilities) and the drawn token's probability.
struct DraftRow {
  std::int32_t token{0};
  std::vector<tokenization::TokenId> ids;
  std::vector<float> probs;
  float q{0.0F};
};

inline constexpr std::size_t kDraftRowTokens = 16;

/// Draws one token from `scores` at `temperature` and reports the row it was
/// drawn from. `map` turns a list index into a token id (empty = identity),
/// for the drawn token and for every reported id. q is the drawn token's
/// probability in the reported row.
[[nodiscard]] inline DraftRow DrawDraft(std::span<const float> scores,
                                        std::span<const std::uint32_t> map,
                                        float temperature, std::uint64_t* rng) {
  std::vector<tokenization::TokenId> raw_ids;
  std::vector<float> raw_probs;
  raw_ids.reserve(kDraftRowTokens);
  raw_probs.reserve(kDraftRowTokens);
  const tokenization::TokenId drawn_raw =
      hip::DrawSampledRow<std::span<const float>>(
          scores, temperature, kDraftRowTokens, rng, raw_ids, raw_probs);
  float q = 0.0F;
  for (std::size_t i = 0; i < raw_ids.size(); ++i) {
    if (raw_ids[i] == drawn_raw) {
      q = raw_probs[i];
    }
  }
  DraftRow row;
  row.ids.reserve(raw_ids.size());
  for (const tokenization::TokenId id : raw_ids) {
    if (map.empty()) {
      row.ids.push_back(id);
    } else {
      if (id >= map.size()) {
        throw std::out_of_range("draft draw map index out of range");
      }
      row.ids.push_back(static_cast<tokenization::TokenId>(map[id]));
    }
  }
  if (map.empty()) {
    row.token = static_cast<std::int32_t>(drawn_raw);
  } else {
    if (drawn_raw >= map.size()) {
      throw std::out_of_range("draft draw map index out of range");
    }
    row.token = static_cast<std::int32_t>(map[drawn_raw]);
  }
  row.probs = raw_probs;
  row.q = q;
  return row;
}

/// True for a request that samples and keeps the operator switch on. With one
/// token left to choose from, the likeliest draft is the better one.
[[nodiscard]] inline bool DrawsDrafts(const sampling::SamplingConfig& config) {
  static const bool enabled = [] {
    const char* env = core::GetEnv("SUPERROC_G4_DRAFT_DRAW");
    return env == nullptr || std::string_view(env) != "0";
  }();
  return enabled && config.temperature > 0.0F && config.top_k != 1;
}

}  // namespace superroc::models::gemma4

#endif  // SUPERROC_MODELS_GEMMA4_DRAFT_DRAW_HPP_
